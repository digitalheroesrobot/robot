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


def _build_surface(mesh_vertices_source, mesh_faces, mesh_source_to_m):
    """Build the product-local surface once for repeated pose updates."""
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
    if surface.n_cells == 0:
        raise ValueError("Could not construct the product surface.")
    return surface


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
    surface=None,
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

    if int(chunk_size) <= 0:
        raise ValueError("chunk_size must be positive.")
    if surface is None:
        surface = _build_surface(
            mesh_vertices_source, mesh_faces, mesh_source_to_m
        )
    elif surface.n_cells == 0:
        raise ValueError("Could not construct the product surface.")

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
                point_cloud = pv.PolyData(points)
                distance_cloud = point_cloud.compute_implicit_distance(surface)
                signed_offsets = np.asarray(
                    distance_cloud.point_data["implicit_distance"],
                    dtype=np.float64,
                )
                keep = (
                    (signed_offsets > 0.0)
                    & (np.abs(signed_offsets - standoff_m) <= tolerance_m)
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


class SurfaceReachabilityCalculator:
    """Cache robot-to-product reachability results independently of the UI."""

    def __init__(self):
        self._map_dir = None
        self._maps = None
        self._cache_key = None
        self._surface_key = None
        self._surface = None
        self.points_by_robot = {}
        self.statistics = {}

    @staticmethod
    def _make_cache_key(
        mesh, object_world_transform, robot_base_world_transforms,
        map_dir, standoff_mm,
    ):
        transform_values = np.concatenate((
            np.asarray(object_world_transform, dtype=np.float64).reshape(-1),
            np.asarray([float(standoff_mm)], dtype=np.float64),
            *[
                np.asarray(robot_base_world_transforms[name], dtype=np.float64).reshape(-1)
                for name in ROBOT_COLORS
            ],
        ))
        return (
            str(Path(map_dir).expanduser().resolve()),
            id(mesh),
            int(len(mesh.vertices)),
            int(len(mesh.faces)),
            tuple(np.round(transform_values, 6).tolist()),
        )

    def update(
        self,
        mesh,
        object_world_transform,
        robot_base_world_transforms,
        map_dir,
        standoff_mm,
    ):
        """Recalculate only when the product, robot frames, or settings change."""
        if mesh is None:
            raise ValueError("A product mesh is required for reachability calculation.")
        if set(robot_base_world_transforms) != set(ROBOT_COLORS):
            raise ValueError("Transforms for robot1, robot2, and robot3 are required.")

        object_transform = np.asarray(object_world_transform, dtype=np.float64)
        if object_transform.shape != (4, 4) or not np.isfinite(object_transform).all():
            raise ValueError("Object World transform must be a finite 4x4 matrix.")
        base_transforms = {
            name: np.asarray(robot_base_world_transforms[name], dtype=np.float64)
            for name in ROBOT_COLORS
        }
        for name, matrix in base_transforms.items():
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid World transform for {name}.")

        cache_key = self._make_cache_key(
            mesh, object_transform, base_transforms, map_dir, standoff_mm
        )
        if cache_key == self._cache_key:
            return False

        resolved_map_dir = cache_key[0]
        if self._maps is None or self._map_dir != resolved_map_dir:
            maps = load_position_maps(resolved_map_dir)
        else:
            maps = self._maps

        mesh_key = (id(mesh), int(len(mesh.vertices)), int(len(mesh.faces)))
        surface = self._surface
        if surface is None or self._surface_key != mesh_key:
            surface = _build_surface(
                mesh.vertices, mesh.faces, mesh_source_to_m=0.001
            )

        points, statistics = filter_maps_at_surface_standoff(
            maps=maps,
            robot_base_world_transforms=base_transforms,
            object_world_transform=object_transform,
            mesh_vertices_source=np.asarray(mesh.vertices, dtype=np.float64),
            mesh_faces=np.asarray(mesh.faces, dtype=np.int64),
            standoff_mm=float(standoff_mm),
            mesh_source_to_m=0.001,
            tolerance_mm=5.0,
            surface=surface,
        )

        self._maps = maps
        self._surface = surface
        self._surface_key = mesh_key
        self._map_dir = resolved_map_dir
        self._cache_key = cache_key
        self.points_by_robot = {
            name: np.asarray(values, dtype=np.float64).copy()
            for name, values in points.items()
        }
        self.statistics = statistics
        return True

    def clear_result(self):
        """Invalidate computed points while retaining loaded voxel maps."""
        self._cache_key = None
        self.points_by_robot = {}
        self.statistics = {}
