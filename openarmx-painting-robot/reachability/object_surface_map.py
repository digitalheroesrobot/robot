"""Project robot position reachability maps onto a moving product surface."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyvista as pv


ROBOT_COLORS = {
    "robot1": "#2878E8",
    "robot2": "#20B45A",
    "robot3": "#F29A38",
}


def load_position_maps(map_dir):
    """Load the existing 5 mm maps without modifying or regenerating them."""
    result = {}
    root = Path(map_dir).expanduser()
    for robot_name in ROBOT_COLORS:
        path = root / f"{robot_name}_position_map.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            indices = np.asarray(data["voxel_indices"], dtype=np.int32)
            origin = np.asarray(data["origin"], dtype=np.float64)
            voxel_size = float(data["voxel_size"])
            metadata = json.loads(str(data["metadata_json"].item()))
        if indices.ndim != 2 or indices.shape[1] != 3 or origin.shape != (3,):
            raise ValueError(f"Invalid position map: {path}")
        if metadata.get("robot") != robot_name:
            raise ValueError(f"Robot metadata mismatch: {path}")
        if voxel_size <= 0.0 or not np.isfinite(voxel_size):
            raise ValueError(f"Invalid voxel size in {path}")
        result[robot_name] = {
            "indices": indices,
            "origin": origin,
            "voxel_size": voxel_size,
            "frame": str(metadata["base_frame"]),
        }
    if len(result) != 3:
        missing = sorted(set(ROBOT_COLORS) - set(result))
        raise FileNotFoundError(
            "All three saved 5 mm position maps are required; missing: "
            + ", ".join(missing)
        )
    return result


def _transform_points(points, matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def filter_maps_at_surface_standoff(
    maps,
    robot_base_world_transforms,
    object_world_transform,
    mesh_vertices_source,
    mesh_faces,
    standoff_mm,
    mesh_source_to_m=0.001,
    tolerance_mm=5.0,
    chunk_size=20000,
):
    """Return robot-specific map points at the requested outside surface offset.

    Position-map coordinates and all ROS transforms are metres. The source STL
    is converted using the same 0.001 scale used by the World STL RViz bridge.
    Returned points are in the 3D Object View's existing actor coordinates:
    source STL units plus the existing World translation.
    """
    object_transform = np.asarray(object_world_transform, dtype=np.float64)
    if object_transform.shape != (4, 4) or not np.isfinite(object_transform).all():
        raise ValueError("Object World transform must be a finite 4x4 matrix.")
    if not np.isfinite(standoff_mm) or standoff_mm <= 0.0:
        raise ValueError("Sprayer standoff must be positive.")
    if not np.isfinite(mesh_source_to_m) or mesh_source_to_m <= 0.0:
        raise ValueError("Mesh source-unit scale must be positive.")

    vertices_source = np.asarray(mesh_vertices_source, dtype=np.float64)
    faces = np.asarray(mesh_faces, dtype=np.int64)
    if (
        vertices_source.ndim != 2 or vertices_source.shape[1] != 3
        or faces.ndim != 2 or faces.shape[1] != 3
        or len(vertices_source) == 0 or len(faces) == 0
    ):
        raise ValueError("Product mesh must contain triangular geometry.")

    vertices_m = vertices_source * float(mesh_source_to_m)
    packed_faces = np.column_stack((
        np.full(len(faces), 3, dtype=np.int64), faces
    )).ravel()
    surface = pv.PolyData(vertices_m, packed_faces).clean()
    surface = surface.compute_normals(
        cell_normals=True,
        point_normals=False,
        consistent_normals=True,
        auto_orient_normals=True,
        inplace=False,
    )
    if surface.n_cells == 0 or "Normals" not in surface.cell_data:
        raise ValueError("Could not calculate product surface normals.")
    cell_normals = np.asarray(surface.cell_data["Normals"], dtype=np.float64)

    object_rotation = object_transform[:3, :3]
    object_translation = object_transform[:3, 3]
    world_to_object_rotation = object_rotation.T
    standoff_m = float(standoff_mm) / 1000.0
    tolerance_m = max(float(tolerance_mm) / 1000.0, 0.5 * max(
        item["voxel_size"] for item in maps.values()
    ))
    bounds = np.asarray(surface.bounds, dtype=np.float64).reshape(3, 2)
    margin = standoff_m + tolerance_m
    lower = bounds[:, 0] - margin
    upper = bounds[:, 1] + margin

    output = {}
    statistics = {}
    for robot_name, map_data in maps.items():
        base_transform = np.asarray(
            robot_base_world_transforms[robot_name], dtype=np.float64
        )
        if base_transform.shape != (4, 4) or not np.isfinite(base_transform).all():
            raise ValueError(f"Invalid World transform for {robot_name}.")

        indices = map_data["indices"]
        robot_points = map_data["origin"] + (
            indices.astype(np.float64) + 0.5
        ) * map_data["voxel_size"]
        world_points = _transform_points(robot_points, base_transform)
        object_points_m = (
            world_points - object_translation
        ) @ world_to_object_rotation.T

        broad_mask = np.all(
            (object_points_m >= lower) & (object_points_m <= upper), axis=1
        )
        candidates = object_points_m[broad_mask]
        selected_chunks = []
        if len(candidates):
            for start in range(0, len(candidates), int(chunk_size)):
                points = candidates[start:start + int(chunk_size)]
                cell_ids, closest_points = surface.find_closest_cell(
                    points, return_closest_point=True
                )
                cell_ids = np.asarray(cell_ids, dtype=np.int64).reshape(-1)
                closest_points = np.asarray(closest_points, dtype=np.float64).reshape(-1, 3)
                delta = points - closest_points
                distances = np.linalg.norm(delta, axis=1)
                signed_offsets = np.einsum(
                    "ij,ij->i", delta, cell_normals[cell_ids]
                )
                keep = (
                    (signed_offsets > 0.0)
                    & (np.abs(distances - standoff_m) <= tolerance_m)
                )
                if np.any(keep):
                    selected_chunks.append(points[keep])

        if selected_chunks:
            selected_object_m = np.concatenate(selected_chunks, axis=0)
            selected_object_source = selected_object_m / float(mesh_source_to_m)
            # Match the current ProductViewer actor matrix exactly. The
            # independent STL actor currently retains its source coordinates.
            view_points = (
                selected_object_source @ object_rotation.T
                + object_translation
            )
        else:
            view_points = np.empty((0, 3), dtype=np.float64)

        output[robot_name] = view_points
        statistics[robot_name] = {
            "map_voxels": int(len(indices)),
            "near_surface_candidates": int(len(candidates)),
            "paint_distance_points": int(len(view_points)),
        }
    return output, statistics
