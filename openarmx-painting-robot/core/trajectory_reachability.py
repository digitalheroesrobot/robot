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


MIN_WORKING_DISTANCE_MM = 50.0


def _recorded_axial_distance_m(record, point, quaternion, scale_to_m):
    """Distance to the recorded surface along the tool +Z axis."""
    surface = np.asarray(record.get("surface_point_product"), dtype=np.float64)
    if surface.shape != (3,) or not np.all(np.isfinite(surface)):
        return None
    axis = Rotation.from_quat(quaternion).as_matrix()[:, 2]
    distance = float(np.dot(surface - point, axis)) * scale_to_m
    return distance if np.isfinite(distance) else None


def _max_standoff_advance_m(record, point, quaternion, scale_to_m, working_distance_mm):
    """Preserve both the absolute floor and the nominal 60% constraint."""
    if working_distance_mm is None:
        return 0.0
    actual_axial_m = _recorded_axial_distance_m(record, point, quaternion, scale_to_m)
    if actual_axial_m is None:
        return 0.0
    nominal_m = working_distance_mm / 1000.0
    minimum_m = max(MIN_WORKING_DISTANCE_MM / 1000., 0.6 * nominal_m)
    return max(0.0, min(0.4 * nominal_m, actual_axial_m - minimum_m))


def _is_hole_record(record, point, scale_to_m):
    """Explicit hole method or legacy native insertion-plane sentinel."""
    if record.get("surface_point_source")=="INTERNAL_BORE_SURFACE":
        return False
    if record.get("_hole_route") is True:
        return True
    if record.get("face_index") == -1:
        surface = np.asarray(record.get("surface_point_product"), dtype=float)
        return surface.shape == (3,) and np.linalg.norm(surface-point)*scale_to_m < 1e-8
    return False


def _is_fixed_x_hole_record(record, point, scale_to_m):
    """Recognize explicit hole provenance even if the boolean tag was lost."""
    return (_is_hole_record(record, point, scale_to_m)
            or record.get("surface_point_source") == "HOLE_INSERTION_PLANE")


def fixed_x_hole_review(records, source_unit):
    """Find groups that need explicit method confirmation, never infer from gap.

    The GUI may ask the operator whether an entire source group is genuinely
    hole-method. A short measured gap alone is not evidence of hole provenance.
    """
    scale = _unit_scale_to_meters(source_unit)
    groups = {}
    protected_groups={int(r.get("group_id",int(r.get("stroke_id",0))+1)) for r in records
                      if r.get("surface_point_source")=="INTERNAL_BORE_SURFACE"}
    for index, record in enumerate(records):
        point = np.asarray(record.get("nozzle_point_product"), dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError(f"Waypoint {index+1}: invalid nozzle position.")
        if _is_fixed_x_hole_record(record, point, scale):
            continue
        quaternion = _normalized_quaternion(record.get("quaternion_product_xyzw"))
        gap = _recorded_axial_distance_m(record, point, quaternion, scale)
        if gap is not None and gap < MIN_WORKING_DISTANCE_MM / 1000. - 1e-8:
            if record.get("surface_point_source")=="INTERNAL_BORE_SURFACE":
                raise ValueError(f"Waypoint {index+1}: internal surface gap is below 50 mm; regenerate route.")
            group = int(record.get("group_id", int(record.get("stroke_id", 0))+1))
            if group in protected_groups:
                raise ValueError(f"Group {group}: separate internal surface waypoints from legacy hole-method rows.")
            groups.setdefault(group, []).append((index+1, gap*1000.))
    return groups


def _validate_internal_bore_record(record, point, quaternion, scale_to_m, working_distance_mm,
                                   fixed_x_filter, robot_name, fixed_x_max_tilt_deg, index):
    """Keep generated insertion-checked TCP and axial gap in the fixed-X workflow."""
    if record.get("surface_point_source")=="INTERNAL_BORE_SURFACE":
        if not fixed_x_filter or robot_name not in ("robot1","robot2","robot3"):
            raise ValueError("Internal bore routes require stationary Analyse Trajectory 2.")
        normal=np.asarray(record.get("surface_normal_product"),dtype=float)
        if normal.shape!=(3,) or not np.all(np.isfinite(normal)) or np.linalg.norm(normal)<1e-9:
            raise ValueError(f"Waypoint {index+1}: internal wall normal unavailable; regenerate route.")
        axis=Rotation.from_quat(quaternion).as_matrix()[:,2]
        if float(-axis@normal/np.linalg.norm(normal))<np.cos(np.deg2rad(fixed_x_max_tilt_deg))-1e-8:
            raise ValueError(f"Waypoint {index+1}: internal tilt exceeds approved angle; regenerate route.")
        gap=_recorded_axial_distance_m(record,point,quaternion,scale_to_m)
        if working_distance_mm is None or gap is None or abs(gap-working_distance_mm/1000.)>1e-7:
            raise ValueError(f"Waypoint {index+1}: internal axial standoff differs from configured distance; regenerate route.")


def nearest_validated_waypoints(report_rows, records):
    """Nearest successfully planned sampled TCP, not maximum robot reach.

    Distances are Euclidean in robot-base millimeters, from the original
    failed TCP to the actual selected PASS pose, including any correction.
    """
    from scipy.spatial import cKDTree
    if len(report_rows)!=len(records):
        raise ValueError("Nearest-waypoint report length mismatch")
    passed=[i for i,row in enumerate(report_rows) if row["result"].strip().upper()=="PASS"]
    failed=[i for i,row in enumerate(report_rows) if row["result"].strip().upper()=="FAIL"]
    if not passed:
        return {i:None for i in failed}
    def coords(row,prefix):
        p=np.array([float(row[prefix+k]) for k in ("x","y","z")])
        if not np.all(np.isfinite(p)):
            raise ValueError("Invalid pose for nearest-waypoint diagnostics")
        return p
    positions=np.array([coords(report_rows[i],"selected_") for i in passed])
    tree=cKDTree(positions)
    groups={}
    for i,p in zip(passed,positions):
        group=int(records[i].get("group_id",1))
        groups.setdefault(group,[]).append((i,p))
    group_trees={g:(items,cKDTree([p for _,p in items])) for g,items in groups.items()}
    output={}
    for i in failed:
        p=coords(report_rows[i],"original_")
        distance,j=tree.query(p)
        nearest=passed[int(j)]
        group=int(records[i].get("group_id",1))
        entry=dict(row=nearest+1,source_group=int(records[nearest].get("group_id",1)),
                   distance_mm=float(distance*1000),same_group=None)
        if group in group_trees:
            items,local_tree=group_trees[group]
            d,j=local_tree.query(p)
            entry["same_group"]=dict(row=items[int(j)][0]+1,distance_mm=float(d*1000))
        output[i]=entry
    return output


def format_nearest_waypoint(value):
    if value is None:
        return "Nearest validated sampled TCP: unavailable (no PASS waypoints)."
    message=(f"Nearest validated sampled TCP: source group {value['source_group']}, "
             f"row {value['row']}, {value['distance_mm']:.3f} mm away.")
    local=value.get("same_group")
    if local is not None and local["row"]!=value["row"]:
        message+=f" Nearest in same source group: row {local['row']}, {local['distance_mm']:.3f} mm."
    return message


def analyze_interactive_trajectory(
    records,
    product_transform,
    source_unit,
    reachability_dir,
    robot_product_transform=None,
    robot_name="robot1",
    progress_callback=None,
    stop_event=None,
    working_distance_mm=None,
    product_world_x_m=None,
    world_x_robot_direction=None,
    conveyor_paint_speed_mm_s=None,
    conveyor_spacing_mm=None,
    conveyor_speed_mm_s=None,
    conveyor_x_min_m=None,
    conveyor_x_max_m=None,
    conveyor_resolution_mm=None,
    fixed_x_filter=False,
    fixed_x_max_tilt_deg=10.,
    fixed_x_paint_speed_mm_s=None,
    fixed_x_min_paint_speed_mm_s=None,
    fixed_x_velocity_scale=1.,
    fixed_x_acceleration_scale=.8,
    fixed_x_candidate_cache=None,
    exterior_adaptive_cap_mm_s=None,
    at3_complete_only=False,
    ros_python_environment=None,
):
    """Run left-arm reachability using the selected robot's product-base transform."""
    if at3_complete_only and (robot_name not in ("robot1","robot2","robot3") or not fixed_x_filter):
        raise ValueError("AT3 early rejection requires stationary analysis.")
    records = [dict(record) for record in records]
    if len(records) < 2:
        raise ValueError("At least two recorded trajectory points are required.")

    # Private analysis metadata; do not change the exported route CSV schema.
    world_x_fields = ("product_world_x_m", "world_x_robot_dx", "world_x_robot_dy", "world_x_robot_dz")
    world_x_metadata = {}
    if product_world_x_m is not None or world_x_robot_direction is not None:
        axis = np.asarray(world_x_robot_direction, dtype=float)
        if (product_world_x_m is None or not np.isfinite(product_world_x_m)
                or axis.shape != (3,) or not np.all(np.isfinite(axis))
                or not np.isclose(np.linalg.norm(axis), 1., atol=1e-8, rtol=0)):
            raise ValueError("Invalid conveyor World X context.")
        world_x_metadata = dict(zip(world_x_fields, (
            f"{float(product_world_x_m):.12f}", *(f"{v:.12f}" for v in axis)
        )))

    conveyor_values = (conveyor_paint_speed_mm_s, conveyor_spacing_mm, conveyor_speed_mm_s,
                       conveyor_x_min_m, conveyor_x_max_m, conveyor_resolution_mm)
    if fixed_x_filter and (not world_x_metadata or any(v is not None for v in conveyor_values)):
        raise ValueError("Fixed-X analysis requires stationary World X and no conveyor timing.")

    if (not np.isfinite(fixed_x_max_tilt_deg) or not 10. <= fixed_x_max_tilt_deg <= 45.
            or (not fixed_x_filter and fixed_x_max_tilt_deg != 10.)):
        raise ValueError("Expanded tilt is limited to 45 degrees and fixed-X analysis only.")

    timing_fields = ("conveyor_paint_speed_m_s", "conveyor_spacing_m", "conveyor_speed_m_s",
                     "conveyor_x_min_m", "conveyor_x_max_m", "conveyor_step_m")
    timing_metadata = {}
    if any(v is not None for v in conveyor_values):
        values = conveyor_values
        if (not world_x_metadata or any(v is None or not np.isfinite(v) for v in values)
                or min(values[:2]) <= 0 or values[2] < 0 or values[3] >= values[4] or values[5] <= 0):
            raise ValueError("Conveyor preview requires valid speed, spacing and World X.")
        timing_metadata = dict(zip(timing_fields, (f"{v/(1. if i in (3,4) else 1000.):.12f}" for i,v in enumerate(values))))

    scale_to_m = _unit_scale_to_meters(source_unit)
    if working_distance_mm is not None:
        working_distance_mm = float(working_distance_mm)
        if not np.isfinite(working_distance_mm) or working_distance_mm < MIN_WORKING_DISTANCE_MM:
            raise ValueError("Sprayer working distance must be at least 50 mm for trajectory analysis.")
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
    base_frame = str(getattr(config_module, "DEFAULT_FRAME", "openarmx_body_link0"))
    if robot_name in ("robot2","robot3"):
        if not fixed_x_filter or os.environ.get("OPENARMX_ANALYSIS_ROBOT")!=robot_name:
            raise ValueError(f"{robot_name} requires its isolated stationary analysis runtime.")
        base_frame=f"openarmx_{robot_name}_body_link0"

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
        main_script = reachability_dir / "Main.py"
        if not main_script.is_file():
            raise FileNotFoundError(f"Reachability entry point not found: {main_script}")

        analysis_script = reachability_dir / "Cartesian_Analysis.py"
        if not analysis_script.is_file():
            raise FileNotFoundError(f"Cartesian analysis backend not found: {analysis_script}")

        input_rows = []
        recorded_distances = []
        hole_count = 0
        surface_fields = ("surface_tool_x_m", "surface_tool_y_m", "surface_tool_z_m", "surface_point_source", "route_method")
        for index, record in enumerate(records):
            point = np.asarray(record.get("nozzle_point_product"), dtype=np.float64)
            if point.shape != (3,) or not np.all(np.isfinite(point)):
                raise ValueError(f"Trajectory point {index + 1} has an invalid product-frame position.")
            quaternion = _normalized_quaternion(
                record.get("quaternion_product_xyzw")
            )
            _validate_internal_bore_record(record,point,quaternion,scale_to_m,working_distance_mm,
                                           fixed_x_filter,robot_name,fixed_x_max_tilt_deg,index)
            group_id = int(record.get("group_id", int(record.get("stroke_id", 0)) + 1))
            if group_id < 1:
                raise ValueError(f"Trajectory point {index + 1} has an invalid group ID.")
            # The picked surface point is preserved even after reachability
            # corrections. Limit additional forward travel by both the
            # configured distance and the remaining recorded axial distance.
            hole_check = _is_fixed_x_hole_record if fixed_x_filter else _is_hole_record
            hole = hole_check(record, point, scale_to_m)
            hole_count += int(hole)
            gap_connector=record.get("surface_point_source")=="SIDE_SPRAY_ON_CONNECTOR"
            if gap_connector and (not fixed_x_filter or not record.get("_atx_side_gap_connector")
                    or record.get("_atx_side_source_group") is None or hole):
                raise ValueError(f"Waypoint {index+1}: invalid side spray-on connector provenance.")
            max_advance = 0.0 if hole or gap_connector or record.get("surface_point_source")=="INTERNAL_BORE_SURFACE" else _max_standoff_advance_m(
                record, point, quaternion, scale_to_m, working_distance_mm
            )
            recorded_distance = _recorded_axial_distance_m(record, point, quaternion, scale_to_m)
            if working_distance_mm is not None and not hole:
                if recorded_distance is None:
                    raise ValueError(f"Waypoint {index+1}: recorded surface distance unavailable; cannot verify 50 mm minimum.")
                if recorded_distance < MIN_WORKING_DISTANCE_MM / 1000. - 1e-8:
                    raise ValueError(f"Waypoint {index+1}: recorded surface gap {recorded_distance*1000:.3f} mm is below the 50 mm minimum.")
                recorded_distances.append(recorded_distance)
            # Tool-local surface offsets are invariant under the rigid
            # product-to-robot transform; keep this metadata separate from
            # the legacy exported route schema.
            side = (fixed_x_filter and not hole
                    and record.get("_atx_side_source_group") is not None
                    and record.get("surface_point_source")!="INTERNAL_BORE_SURFACE")
            curvature = (fixed_x_filter and not hole and not side
                         and record.get("_atx_curvature_surface") is True
                         and record.get("surface_point_source")=="PICKED_SURFACE")
            surface_metadata = {"route_method": "HOLE" if hole else ("SIDE_SURFACE" if side else
                                "CURVATURE_SURFACE" if curvature else "SURFACE")}
            if side:
                # Internal analysis metadata only; the controller export is unchanged.
                window = record.get("_atx_window_s")
                if window is not None and np.isfinite(float(window)) and float(window)>0:
                    surface_metadata["side_window_s"] = f"{float(window):.12f}"
            if curvature and record.get("_atx_calculated_speed") is True and exterior_adaptive_cap_mm_s is not None:
                duration=float(record["_atx_painting_time_s"])
                window=float(record["_atx_window_s"])
                cap=float(exterior_adaptive_cap_mm_s)
                target=float(record["_atx_target_speed_mm_s"])
                if (not np.isfinite([duration,window,cap,target]).all()
                        or not 0<target<=cap<=350. or duration<=0
                        or not np.isclose(duration,window,atol=1e-8,rtol=0)):
                    raise ValueError("Invalid calculated exterior adaptive painting slot.")
                surface_metadata.update(exterior_window_s=f"{duration:.12f}",
                                        exterior_cap_mm_s=f"{cap:.12f}")
            if not hole and recorded_distance is not None and working_distance_mm is not None:
                surface = np.asarray(record["surface_point_product"], dtype=float)
                offset = Rotation.from_quat(quaternion).as_matrix().T @ (surface-point) * scale_to_m
                surface_metadata.update(dict(zip(surface_fields[:4], (
                    *(f"{v:.12f}" for v in offset),
                    str(record.get("surface_point_source", "RECORDED_OR_LEGACY_INFERRED")),
                ))))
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
                "stroke_id": str(record.get("stroke_id", group_id)),
                "working_distance_mm": "" if working_distance_mm is None else f"{working_distance_mm:.9f}",
                "max_standoff_advance_m": f"{max_advance:.12f}",
                "recorded_standoff_m": "" if hole or recorded_distance is None else f"{recorded_distance:.12f}",
                **world_x_metadata,
                **timing_metadata,
                **surface_metadata,
            })

        fields = ["t", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id", "stroke_id", "working_distance_mm", "max_standoff_advance_m", "recorded_standoff_m"]
        if world_x_metadata:
            fields.extend(world_x_fields)
        if timing_metadata:
            fields.extend(timing_fields)
        fields.extend(surface_fields)
        if any("side_window_s" in row for row in input_rows):
            fields.append("side_window_s")
        if any("exterior_window_s" in row for row in input_rows):
            fields.extend(("exterior_window_s","exterior_cap_mm_s"))
        if progress_callback is not None and working_distance_mm is not None and recorded_distances:
            progress_callback(
                f"[CONTROL STATION] Nominal={working_distance_mm:.3f}mm; "
                f"minimum for advancement={max(50., .6*working_distance_mm):.3f}mm; "
                f"recorded gap={min(recorded_distances)*1000:.3f}..{max(recorded_distances)*1000:.3f}mm"
            )
        if progress_callback is not None and hole_count:
            progress_callback(f"[CONTROL STATION] Hole method: {hole_count} insertion-plane poses; "
                              "surface-gap rule not applicable; no standoff/tilt correction; collision checks retained.")
        with input_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(input_rows)

        command = [
            sys.executable,
            "-u",
            str(main_script),
            "--search-script", str(analysis_script),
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
            # Fast analysis mode: Stage 1 only, with +/- 5 mm robot-base Z
            # offsets up to the existing 10 mm TCP correction bound.
            "--stage1-only",
            "--stage1-vertical-step", "0.005",
            "--stage1-vertical-limit", "0.010",
            "--stop-file", str(stop_file),
        ]
        if fixed_x_filter:
            command.extend(("--fixed-x-filter","--fixed-x-max-tilt-deg",str(float(fixed_x_max_tilt_deg))))
        if fixed_x_filter and fixed_x_paint_speed_mm_s is not None:
            command.extend(("--fixed-x-paint-speed-mm-s",str(float(fixed_x_paint_speed_mm_s)),
                            "--fixed-x-velocity-scale",str(float(fixed_x_velocity_scale)),
                            "--fixed-x-acceleration-scale",str(float(fixed_x_acceleration_scale))))
        if fixed_x_min_paint_speed_mm_s is not None:
            if robot_name not in ("robot1","robot2","robot3") or not fixed_x_filter or at3_complete_only:
                raise ValueError("Adaptive speed is only available in stationary AT2")
            command.extend(("--fixed-x-min-paint-speed-mm-s",str(float(fixed_x_min_paint_speed_mm_s))))
        cache_path = work / "fixed-x-candidate-cache.json"
        if fixed_x_filter and (fixed_x_paint_speed_mm_s == 150. or fixed_x_min_paint_speed_mm_s is not None):
            # Session-local hints only. Never part of the exported plan.
            try:
                cache_text=json.dumps(fixed_x_candidate_cache or {"schema":1,"entries":{}},allow_nan=False)
                if len(cache_text.encode("utf-8"))<=4_000_000:
                    cache_path.write_text(cache_text,encoding="utf-8")
            except (OSError,ValueError,TypeError):
                pass
            command.extend(("--fixed-x-candidate-cache",str(cache_path)))
        # The painting editor can be started without sourcing ROS. Ensure
        # the actual analysis client uses the same setup/domain as readiness.
        from core.robot1_reachability_runtime import Robot1ReachabilityRuntime
        runtime=Robot1ReachabilityRuntime(Path(reachability_dir).parent)
        if ros_python_environment is None:
            from core.robot3_stationary import stationary_environment
            ros_python_environment=stationary_environment(runtime,Path(reachability_dir),progress_callback or print,
                stage="AT3" if at3_complete_only else "AT2",robot_name=robot_name)
        python,env=ros_python_environment
        command[0]=python
        command=runtime.sourced_command(command)
        process = subprocess.Popen(
            command,
            cwd=str(reachability_dir),
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            env={**env, "PYTHONUNBUFFERED": "1",
                 "OPENARMX_AT3_COMPLETE_ONLY": "1" if at3_complete_only else "0"},
        )
        output_text = ""
        from collections import deque
        # The ordinary stdout tail loses early-group failures. Keep small
        # independent histories so the final report includes recovery evidence.
        recovery_logs={tag:deque(maxlen=20) for tag in ("ENDPOINT","CANDIDATES","CACHE","RESCUE")}
        def collect_recovery(line):
            if fixed_x_filter:
                for tag,history in recovery_logs.items():
                    if f"[FIXED X {tag}]" in line:
                        history.append(line.strip()[:500])
                        break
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
                                collect_recovery(line)
                                if progress_callback is not None:
                                    progress_callback(line.rstrip("\r\n"))
                    # Drain any output already buffered after process exit.
                    for line in process.stdout:
                        output_text = (output_text + line)[-12000:]
                        collect_recovery(line)
                        if progress_callback is not None:
                            progress_callback(line.rstrip("\r\n"))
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
        finally:
            if process.stdout is not None:
                process.stdout.close()

        stopped = stop_file.is_file() or (fixed_x_filter and stop_event is not None and stop_event.is_set())
        if return_code not in (0, 2):
            raise RuntimeError(
                f"{robot_name.upper()} reachability process failed "
                f"(exit code {return_code}).\n{output_text[-12000:]}"
            )
        rejection_path=Path(str(report_csv)+".at3-rejection.json")
        if at3_complete_only and rejection_path.is_file():
            data=json.loads(rejection_path.read_text(encoding="utf-8"))
            passed=data["pass_count"]
            indices=data["failed_indices"]
            if (return_code!=2 or data["input_count"]!=len(records)
                    or type(passed) is not int or not 0<=passed<len(records)
                    or not indices or any(type(i) is not int or not 0<=i<len(records) for i in indices)):
                raise RuntimeError("Invalid AT3 early rejection report")
            return dict(at3_rejected=True,stopped=stopped,input_count=len(records),pass_count=passed,
                fail_count=0,unprocessed_count=len(records)-passed,failed_indices=indices,
                painting_plan_error=str(data["reason"]),results=[])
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

        if fixed_x_filter and not stopped:
            geometry_path=Path(str(report_csv)+".geometry.json")
            geometry_details=json.loads(geometry_path.read_text(encoding="utf-8")) if geometry_path.is_file() else {}
            nearest=nearest_validated_waypoints(report_rows,records)
            for item in results:
                if item["status"]!="FAIL":
                    continue
                index=item["index"]
                item["nearest_validated"]=nearest[index]
                if item["path_status"]=="FIXED_X_OUTSIDE_GEOMETRIC_ENVELOPE":
                    detail=geometry_details.get(str(index+1))
                    if not detail or detail.get("outside") is not True:
                        raise RuntimeError(f"Missing geometric rejection proof for row {index+1}; route unchanged.")
                    item["geometry_diagnostic"]=detail
                if progress_callback:
                    progress_callback(f"[FIXED X] Source row {index+1}: {item['path_status']}. "
                                      +format_nearest_waypoint(nearest[index]))

        conveyor_preview = None
        preview_path = Path(str(report_csv) + ".conveyor.json")
        if timing_metadata and not stopped and preview_path.is_file():
            with preview_path.open(encoding="utf-8") as stream:
                conveyor_preview = json.load(stream)
        dynamics_path = Path(str(report_csv)+".dynamics.json")
        dynamics = (json.loads(dynamics_path.read_text(encoding="utf-8"))
                    if fixed_x_filter and not stopped and dynamics_path.is_file() else None)
        painting_plan = None
        painting_plan_error = (dynamics or {}).get("joint_candidate_error")
        candidate_path = Path(str(report_csv) + ".painting-plan.json")
        if fixed_x_filter and not stopped and candidate_path.is_file():
            try:
                painting_plan = json.loads(candidate_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                painting_plan_error = f"Joint candidate could not be read: {exc}"
                if progress_callback:
                    progress_callback(f"[PAINT PLAN] {painting_plan_error}; CSV still available.")
        if fixed_x_filter and not stopped and painting_plan is None and not painting_plan_error:
            painting_plan_error = "No joint candidate was produced; review Analyse Trajectory 2 logs."
        candidate_cache=None
        if fixed_x_filter and not stopped and cache_path.is_file():
            try:
                if cache_path.stat().st_size<=4_000_000:
                    candidate_cache=json.loads(cache_path.read_text(encoding="utf-8"))
            except (OSError,ValueError):
                pass
        return {
            "fixed_x_candidate_cache":candidate_cache,
            "fixed_x_recovery_log":[line for history in recovery_logs.values() for line in history],
            "painting_plan": painting_plan,
            "painting_plan_error": painting_plan_error,
            "fixed_x_dynamics": dynamics,
            "conveyor_preview": conveyor_preview,
            "fixed_x_filter": fixed_x_filter,
            "fixed_x_max_tilt_deg": float(fixed_x_max_tilt_deg) if fixed_x_filter else None,
            "fixed_x_hole_indices": [i for i, row in enumerate(input_rows)
                                     if row["route_method"] == "HOLE"] if fixed_x_filter else [],
            "product_world_x_m": product_world_x_m,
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



def write_conveyor_preview_csv(path, preview, robot_name, *, fixed_path=None):
    """Export the unchanged moving preview, optionally with a fixed-group CSV.

    The fixed export removes only each waypoint's within-group conveyor
    translation. It is not a separate reachability/collision certificate.
    """
    if (not preview or preview.get("status") != "TIMED_KINEMATIC_PREVIEW"
            or preview.get("failures") or not preview.get("analysis_only")):
        raise ValueError("Incomplete conveyor preview cannot be exported")
    fields = ["t","x","y","z","qx","qy","qz","qw","group_id"]
    entry_x = float(preview["entry_world_x_m"])
    speed = float(preview["conveyor_speed_mm_s"])
    if not np.isfinite(entry_x) or not np.isfinite(speed) or speed < 0.:
        raise ValueError("Invalid conveyor preview entry or speed")
    rows = []
    previous_time = -1.
    seen = set()
    # Groups have already been scheduled at physical conveyor positions.
    # Sort by time (equivalent to X for positive speed), never retime samples.
    if any(not group.get("world_x_m") or not group.get("times_s") for group in preview["groups"]):
        raise ValueError("Empty conveyor group window")
    groups = sorted(preview["groups"], key=lambda group: float(group["times_s"][0]))
    for group in groups:
        n = len(group["row_indices"])
        if not n or any(len(group[key]) != n for key in ("times_s","world_x_m","targets")):
            raise ValueError("Incomplete conveyor group")
        audits = group.get("alternatives") or [None]*n
        if len(audits) != n:
            raise ValueError("Incomplete replacement audit")
        for index, t, x, target, audit in zip(group["row_indices"], group["times_s"],
                                        group["world_x_m"], group["targets"], audits):
            if (index in seen or not np.isfinite(t) or t < 0 or t <= previous_time
                    or not np.isfinite(x) or not np.isclose(x,entry_x+t*speed/1000.,atol=1e-8,rtol=0)
                    or not all(np.isfinite(float(target[k])) for k in ("x","y","z","qx","qy","qz","qw"))
                    or not np.isclose(np.linalg.norm([target[k] for k in ("qx","qy","qz","qw")]),1.,atol=1e-8,rtol=0)):
                raise ValueError("Invalid conveyor waypoint coverage or timing")
            seen.add(index)
            previous_time = t
            row = {"t": t, "group_id": group["group_id"],
                   **{k: target[k] for k in fields[1:8]}}
            if audit is not None:
                values = [audit[k] for k in ("tilt_deg","standoff_mm","aim_error_mm","tcp_deviation_mm")]
                surface = np.asarray(audit["surface_robot_m"],dtype=float)
                if (not np.all(np.isfinite(values)) or not 0 <= values[0] <= 10.000001
                        or values[1] < 50.-1e-7 or not 0 <= values[2] <= .1000001
                        or values[3] < 0 or surface.shape != (3,) or not np.all(np.isfinite(surface))):
                    raise ValueError("Invalid replacement audit")
                # Verify the exported pose still aims at the declared point.
                axis=Rotation.from_quat([target[k] for k in ("qx","qy","qz","qw")]).as_matrix()[:,2]
                point=np.asarray([target[k] for k in ("x","y","z")])+values[1]/1000.*axis
                if np.linalg.norm(point-surface)>.000100001:
                    raise ValueError("Replacement CSV fails surface aim check")
            rows.append(row)
    if not rows or seen != set(range(1, int(preview["input_count"])+1)):
        raise ValueError("Missing conveyor waypoint")
    # Prepare both outputs completely before writing any final file.
    moving_path = Path(path)
    moving_audit = json.dumps({**preview, "groups": groups, "robot": robot_name,
        "warning": "OFFLINE PREVIEW ONLY; moving collision and transfers not validated. Do not execute or re-import as a product-local path."},
        indent=2, allow_nan=False)
    outputs = [(Path(str(moving_path)+".analysis.json"), moving_audit, False)]
    csv_outputs = [(moving_path, rows, True)]
    if fixed_path is not None:
        fixed_path = Path(fixed_path)
        destinations = [moving_path, Path(str(moving_path)+".analysis.json"),
                        fixed_path, Path(str(fixed_path)+".analysis.json")]
        if len(set(p.resolve() for p in destinations)) != len(destinations):
            raise ValueError("Moving and fixed export destinations must be different.")
        fixed_rows, fixed_audit = _fixed_group_export(preview, groups, robot_name)
        outputs.append((Path(str(fixed_path)+".analysis.json"),
                        json.dumps(fixed_audit, indent=2, allow_nan=False), False))
        csv_outputs.append((fixed_path, fixed_rows, True))

    # Stage all files first; publish audits before CSVs. A temporary-file
    # write failure must not leave a partially prepared output.
    staged = []
    try:
        for destination, content, is_csv in outputs + csv_outputs:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                    newline="" if is_csv else None, dir=destination.parent,
                    prefix="."+destination.name+".", suffix=".tmp", delete=False) as stream:
                staged.append((Path(stream.name), destination))
                if is_csv:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(content)
                else:
                    stream.write(content)
        for temporary, destination in staged:
            os.replace(temporary, destination)
    finally:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)


def _fixed_group_export(preview, groups, robot_name):
    """Freeze each group at its own planned starting World X in robot space."""
    from core.conveyor_export_format import rigid_transform
    context = preview.get("frame_context")
    if not context:
        raise ValueError("Fixed CSV requires the robot World transform from analysis.")
    world_robot = rigid_transform(context["world_robot"])
    world_product = rigid_transform(context["world_product_reference"])
    if not np.isclose(world_product[0, 3], float(preview["reference_world_x_m"]),
                      rtol=0, atol=1e-8):
        raise ValueError("Product reference X differs from its saved World transform.")
    # A factory World X translation must be expressed in robot coordinates.
    direction = world_robot[:3, :3].T @ np.array([1., 0., 0.])
    rows, group_reports = [], []
    for group in groups:
        start_x = float(group["world_x_m"][0])
        first_row = len(rows)
        fixed_targets = []
        for x, target in zip(group["world_x_m"], group["targets"]):
            shift = (float(x)-start_x)*direction
            xyz = np.asarray([target[k] for k in ("x","y","z")], dtype=float)-shift
            # Match the original static CSV's legacy 0.01 s placeholder clock.
            # No conveyor waiting time is included; this is NOT transfer timing.
            row = {"t": f"{len(rows)*.01:.2f}", "group_id": group["group_id"],
                   **dict(zip(("x","y","z"), map(float, xyz))),
                   **{k: target[k] for k in ("qx","qy","qz","qw")}}
            rows.append(row)
            fixed_targets.append(row.copy())
        group_reports.append({"group_id": group["group_id"],
            "start_world_x_m": start_x, "end_world_x_m": start_x,
            "source_row_indices": list(group["row_indices"]),
            "csv_row_start": first_row+1, "csv_row_end": len(rows),
            "targets": fixed_targets})
    audit = dict(status="FIXED_GROUP_KINEMATIC_PREVIEW", analysis_only=True,
        collision_status="FIXED_GROUP_COLLISIONS_NOT_VALIDATED",
        conveyor_speed_mm_s=0., source_conveyor_speed_mm_s=preview["conveyor_speed_mm_s"],
        input_count=len(rows), reference_world_x_m=preview["reference_world_x_m"],
        robot=robot_name, frame_context=context, groups=group_reports,
        clock_basis="LEGACY_STATIC_0.01S_PLACEHOLDER",
        warning="OFFLINE PREVIEW ONLY. Hold the product at the listed World X for each group. "
                "Reposition the product between groups; those transfers and fixed-pose "
                "reachability/collision checks have not been validated. Do not execute "
                "as a synchronized conveyor job or re-import as a product-local path.")
    return rows, audit
