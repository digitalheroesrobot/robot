#!/usr/bin/env python3
"""Visualize a reachability map HDF5 file using PyVista.

Usage:
    python visualize.py assets/quick.h5
    python visualize.py assets/quick.h5 --threshold 0.3
    python visualize.py assets/quick.h5 --metric manipulability
    python visualize.py assets/quick.h5 --metric isotropy
    python visualize.py assets/quick.h5 --metric asada
    python visualize.py assets/quick.h5 --metric asada_isotropy
    python visualize.py assets/quick.h5 --clip
    python visualize.py assets/quick.h5 --no-robot
    python visualize.py assets/quick.h5 --screenshot out.png
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv

from reachability_map.hdf5_io import read_hdf5

# Visual mesh files bundled with rtbdata (roboticstoolbox's data package).
_RTBDATA_XACRO = (
    Path(__file__).parent
    / ".venv/lib/python3.12/site-packages/rtbdata/xacro"
)

# Panda: maps URDF link name → mesh filename relative to the meshes/visual dir.
# finger.dae is shared by both fingers (they are mirror images).
_PANDA_MESH_DIR = _RTBDATA_XACRO / "franka_description/meshes/visual"
_PANDA_LINK_MESHES: dict[str, str] = {
    "panda_link0":       "link0.dae",
    "panda_link1":       "link1.dae",
    "panda_link2":       "link2.dae",
    "panda_link3":       "link3.dae",
    "panda_link4":       "link4.dae",
    "panda_link5":       "link5.dae",
    "panda_link6":       "link6.dae",
    "panda_link7":       "link7.dae",
    "panda_hand":        "hand.dae",
    "panda_leftfinger":  "finger.dae",
    "panda_rightfinger": "finger.dae",
}
_PANDA_HOME_Q = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 2.0, np.pi / 4], dtype=float)
_PANDA_FINGER_OPENING = 0.04
_PANDA_VISUAL_RPY: dict[str, tuple[float, float, float]] = {
    "panda_rightfinger": (0.0, 0.0, np.pi),
}
_UR10_HOME_Q = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0], dtype=float)

# UR10: maps URDF link name → mesh filename relative to the meshes/ur10/visual dir.
_UR10_MESH_DIR = _RTBDATA_XACRO / "ur_description/meshes/ur10/visual"
_UR10_LINK_MESHES: dict[str, str] = {
    "base_link":     "base.dae",
    "shoulder_link": "shoulder.dae",
    "upper_arm_link": "upperarm.dae",
    "forearm_link":  "forearm.dae",
    "wrist_1_link":  "wrist1.dae",
    "wrist_2_link":  "wrist2.dae",
    "wrist_3_link":  "wrist3.dae",
}


@dataclass
class RobotVisual:
    mesh: pv.PolyData
    render_kwargs: dict[str, Any] = field(default_factory=dict)


_METRIC_CONFIG = {
    "reachability": {
        "data_key": "reachability_index",
        "scalar_name": "reachability",
        "label": "Reachability",
        "default_clim": (0.0, 1.0),
    },
    "manipulability": {
        "data_key": "manipulability_index",
        "scalar_name": "manipulability",
        "label": "Manipulability",
        "default_clim": None,
    },
    "isotropy": {
        "data_key": "isotropy_index",
        "scalar_name": "isotropy",
        "label": "Isotropy",
        "default_clim": (0.0, 1.0),
    },
    "asada": {
        "data_key": "asada_index",
        "scalar_name": "asada",
        "label": "Asada Index",
        "default_clim": None,
    },
    "asada_isotropy": {
        "data_key": "asada_isotropy_index",
        "scalar_name": "asada_isotropy",
        "label": "Asada Isotropy",
        "default_clim": (0.0, 1.0),
    },
    "gravity_margin": {
        "data_key": "gravity_margin_index",
        "scalar_name": "gravity_margin",
        "label": "Gravity Margin",
        "default_clim": None,
    },
    "gravity_asada": {
        "data_key": "gravity_asada_index",
        "scalar_name": "gravity_asada",
        "label": "Gravity-Comp. Asada",
        "default_clim": None,
    },
}


def _base_to_world_transform(attrs: dict) -> np.ndarray | None:
    """Return 4x4 base-to-world SE(3) from HDF5 attrs, or None if not stored."""
    rot = attrs.get("base_rotation_deg")
    trans = attrs.get("base_translation_m")
    if rot is None and trans is None:
        return None
    from scipy.spatial.transform import Rotation
    T = np.eye(4, dtype=float)
    if rot is not None:
        T[:3, :3] = Rotation.from_euler("xyz", rot, degrees=True).as_matrix()
    if trans is not None:
        T[:3, 3] = np.asarray(trans, dtype=float)
    return T


def _transform_matrix(
    xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rpy: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    rx = np.array(
        [[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]],
        dtype=float,
    )
    ry = np.array(
        [[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]],
        dtype=float,
    )
    rz = np.array(
        [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )

    T = np.eye(4, dtype=float)
    T[:3, :3] = rz @ ry @ rx
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


def _normalize_rgba_array(colors: np.ndarray | None) -> np.ndarray | None:
    if colors is None:
        return None

    rgba = np.asarray(colors)
    if rgba.ndim != 2 or rgba.shape[1] not in (3, 4):
        return None

    rgba = rgba.astype(np.float32, copy=False)
    if rgba.shape[1] == 3:
        alpha = np.ones((rgba.shape[0], 1), dtype=np.float32)
        if rgba.max(initial=0.0) > 1.0:
            alpha *= 255.0
        rgba = np.hstack([rgba, alpha])

    if rgba.max(initial=0.0) <= 1.0:
        rgba *= 255.0

    return np.clip(np.round(rgba), 0, 255).astype(np.uint8)


def _normalize_rgba(color: np.ndarray | None) -> np.ndarray | None:
    rgba = _normalize_rgba_array(None if color is None else np.asarray([color]))
    if rgba is None:
        return None
    return rgba[0]


def _material_rgba(material: Any) -> np.ndarray | None:
    if material is None:
        return None

    for attr in ("main_color", "baseColorFactor", "diffuse"):
        value = getattr(material, attr, None)
        rgba = _normalize_rgba(value)
        if rgba is not None:
            return rgba

    return None


def _geometry_face_rgba(geom: Any) -> np.ndarray | None:
    visual = getattr(geom, "visual", None)
    face_colors = _normalize_rgba_array(getattr(visual, "face_colors", None))
    if face_colors is not None and len(face_colors) == len(geom.faces):
        return face_colors

    vertex_colors = _normalize_rgba_array(getattr(visual, "vertex_colors", None))
    if vertex_colors is not None and len(vertex_colors) == len(geom.vertices):
        face_rgba = vertex_colors[geom.faces].astype(np.float32).mean(axis=1)
        return np.clip(np.round(face_rgba), 0, 255).astype(np.uint8)

    solid_rgba = _material_rgba(getattr(visual, "material", None))
    if solid_rgba is not None:
        return np.repeat(solid_rgba[None, :], len(geom.faces), axis=0)

    return None


def _dae_to_polydata(path: Path) -> RobotVisual:
    """Load a Collada (.dae) mesh file and return geometry plus render hints.

    Applies each scene-graph transform before combining sub-meshes.  This
    preserves both intra-file placement and per-submesh materials, which would
    otherwise collapse to a single fallback color when calling to_geometry().
    """
    import trimesh

    scene = trimesh.load(str(path), force="scene")
    vertices_parts: list[np.ndarray] = []
    faces_parts: list[np.ndarray] = []
    face_rgba_parts: list[np.ndarray] = []
    face_color_complete = True
    vertex_offset = 0

    for node_name in scene.graph.nodes_geometry:
        node_transform, geom_name = scene.graph[node_name]
        geom = scene.geometry[geom_name]

        vertices = trimesh.transform_points(geom.vertices, node_transform).astype(np.float32)
        faces = np.asarray(geom.faces, dtype=np.int_).copy() + vertex_offset
        face_rgba = _geometry_face_rgba(geom)

        vertices_parts.append(vertices)
        faces_parts.append(faces)
        if face_rgba is not None:
            face_rgba_parts.append(face_rgba)
        else:
            face_color_complete = False

        vertex_offset += len(vertices)

    if not vertices_parts:
        raise ValueError(f"No geometry found in mesh: {path}")

    vertices = np.vstack(vertices_parts)
    faces = np.vstack(faces_parts)
    pv_faces = np.hstack([
        np.full((len(faces), 1), 3, dtype=np.int_),
        faces,
    ]).ravel()
    mesh = pv.PolyData(vertices, pv_faces)

    if face_color_complete and face_rgba_parts:
        mesh.cell_data["rgba"] = np.vstack(face_rgba_parts)
        return RobotVisual(
            mesh=mesh,
            render_kwargs={"scalars": "rgba", "rgb": True, "preference": "cell"},
        )

    combined = scene.to_geometry()
    solid_rgba = _material_rgba(getattr(getattr(combined, "visual", None), "material", None))
    if solid_rgba is not None:
        return RobotVisual(
            mesh=mesh,
            render_kwargs={
                "color": tuple((solid_rgba[:3] / 255.0).tolist()),
                "opacity": float(solid_rgba[3] / 255.0),
            },
        )

    return RobotVisual(mesh=mesh)


def _panda_link_transform(robot: Any, q: np.ndarray, link_name: str) -> np.ndarray:
    if link_name == "panda_leftfinger":
        hand_T = robot.fkine(q, end="panda_hand").A
        return hand_T @ _transform_matrix((0.0, 0.0, 0.0584)) @ _transform_matrix((0.0, _PANDA_FINGER_OPENING, 0.0))

    if link_name == "panda_rightfinger":
        hand_T = robot.fkine(q, end="panda_hand").A
        return hand_T @ _transform_matrix((0.0, 0.0, 0.0584)) @ _transform_matrix((0.0, -_PANDA_FINGER_OPENING, 0.0))

    return robot.fkine(q, end=link_name).A


def load_robot_meshes(robot_name: str, q: np.ndarray | None = None, base_transform: np.ndarray | None = None) -> list[RobotVisual]:
    """Return robot link geometry at joint config *q* with render metadata.

    Uses roboticstoolbox for forward kinematics and the DAE mesh files
    bundled with rtbdata for geometry. If *q* is None, known robots use their
    canonical home/ready poses and other robots default to all joints at zero.

    Parameters
    ----------
    robot_name:
        Robot model name as stored in the HDF5 attrs (e.g. "Panda", "UR10").
    """
    import roboticstoolbox as rtb

    robot_name_upper = robot_name.upper()
    if robot_name_upper == "UR10":
        robot = rtb.models.UR10()
        mesh_dir = _UR10_MESH_DIR
        link_meshes = _UR10_LINK_MESHES
    else:
        robot = rtb.models.Panda()
        mesh_dir = _PANDA_MESH_DIR
        link_meshes = _PANDA_LINK_MESHES

    if q is None:
        if robot_name_upper == "PANDA":
            q = np.asarray(getattr(robot, "qr", _PANDA_HOME_Q), dtype=float).copy()
        elif robot_name_upper == "UR10":
            q = _UR10_HOME_Q.copy()
        else:
            q = np.zeros(robot.n)

    # Collect all links: arm links + gripper links
    all_links: list[str] = [l.name for l in robot.links]
    for g in robot.grippers:
        all_links.extend(gl.name for gl in g.links)

    meshes: list[RobotVisual] = []
    for link_name in all_links:
        mesh_file = link_meshes.get(link_name)
        if mesh_file is None:
            continue

        mesh_path = mesh_dir / mesh_file
        if not mesh_path.exists():
            print(f"Warning: mesh not found for {link_name}: {mesh_path}", file=sys.stderr)
            continue

        # Panda gripper fingers are handled manually here because RTB's fkine
        # returns an incorrect offset for panda_rightfinger in this model.
        if robot_name_upper == "PANDA":
            T = _panda_link_transform(robot, q, link_name)
        else:
            T = robot.fkine(q, end=link_name).A  # .A gives the numpy ndarray

        visual_T = _transform_matrix(rpy=_PANDA_VISUAL_RPY.get(link_name, (0.0, 0.0, 0.0)))

        visual = _dae_to_polydata(mesh_path)
        visual.mesh.transform(T @ visual_T, inplace=True)
        if base_transform is not None:
            visual.mesh.transform(base_transform, inplace=True)
        meshes.append(visual)

    return meshes


def build_grid(data: dict, metric: str) -> pv.ImageData:
    """Convert HDF5 data to a PyVista ImageData (uniform voxel grid)."""
    metric_cfg = _METRIC_CONFIG[metric]
    values = data[metric_cfg["data_key"]]
    origin = data["grid_attrs"]["origin"]   # [x0, y0, z0]
    delta = float(data["grid_attrs"]["delta"])

    grid = pv.ImageData()
    grid.dimensions = np.array(values.shape) + 1   # cell data → n+1 points per axis
    grid.origin = origin - delta / 2
    grid.spacing = (delta, delta, delta)
    grid.cell_data[metric_cfg["scalar_name"]] = values.flatten(order="F")
    return grid


def make_title(data: dict, metric: str) -> str:
    a = data["attrs"]
    return (
        f"{a.get('robot_name', 'robot')}  |  "
        f"gripper: {a.get('gripper_link', '?')}  |  "
        f"δ={a.get('xyz_delta', '?')} m  |  "
        f"N orientations: {a.get('n_orientations', '?')}  |  "
        f"metric: {_METRIC_CONFIG[metric]['label']}"
    )


def metric_color_limits(data: dict, metric: str) -> list[float]:
    metric_cfg = _METRIC_CONFIG[metric]
    if metric_cfg["default_clim"] is not None:
        return list(metric_cfg["default_clim"])

    values = data[metric_cfg["data_key"]]
    max_value = float(np.max(values, initial=0.0))
    return [0.0, max_value if max_value > 0.0 else 1.0]


def visualize(
    hdf5_path: str,
    metric: str = "reachability",
    threshold: float = 0.0,
    clip: bool = False,
    show_robot: bool = True,
    screenshot: str | None = None,
    cmap: str = "viridis",
) -> None:
    data = read_hdf5(hdf5_path)
    metric_cfg = _METRIC_CONFIG[metric]
    scalar_name = metric_cfg["scalar_name"]
    label = metric_cfg["label"]
    grid = build_grid(data, metric)

    # Apply threshold — always strip zero-valued voxels
    thresh_val = max(threshold, 1e-6)
    threshed = grid.threshold(thresh_val, scalars=scalar_name)

    T_world = _base_to_world_transform(data["attrs"])
    if T_world is not None:
        threshed.transform(T_world, inplace=True)

    if threshed.n_cells == 0:
        print(f"No voxels above {label.lower()} threshold {threshold:.2f}. Try a lower value.")
        sys.exit(1)

    n_total = grid.n_cells
    n_shown = threshed.n_cells
    print(
        f"Showing {n_shown:,} / {n_total:,} voxels  "
        f"({label.lower()} threshold ≥ {thresh_val:.3f})"
    )

    scalar_bar_args = dict(
        title=label,
        title_font_size=14,
        label_font_size=12,
        n_labels=5,
        fmt="%.2f",
    )
    clim = metric_color_limits(data, metric)

    pl = pv.Plotter(title=make_title(data, metric))

    if clip:
        pl.add_mesh_clip_plane(
            threshed,
            scalars=scalar_name,
            cmap=cmap,
            clim=clim,
            opacity=0.9,
            scalar_bar_args=scalar_bar_args,
        )
    else:
        pl.add_mesh(
            threshed,
            scalars=scalar_name,
            cmap=cmap,
            clim=clim,
            opacity=0.6,
            scalar_bar_args=scalar_bar_args,
        )

    if show_robot:
        robot_name = data["attrs"].get("robot_name", "Panda")
        print(f"Loading robot geometry ({robot_name})...")
        robot_meshes = load_robot_meshes(robot_name, base_transform=T_world)
        for visual in robot_meshes:
            render_kwargs = dict(visual.render_kwargs)
            if "color" not in render_kwargs and "scalars" not in render_kwargs:
                render_kwargs["color"] = "lightgrey"
            render_kwargs.setdefault("opacity", 1.0)
            pl.add_mesh(visual.mesh, smooth_shading=True, **render_kwargs)

    pl.add_axes()
    pl.show_grid()

    if screenshot:
        pl.screenshot(screenshot)

    pl.show()


def main() -> None:
    p = argparse.ArgumentParser(
        description="Visualize a reachability map HDF5 file with PyVista.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("hdf5", metavar="FILE", help="Path to the reachability HDF5 file.")
    p.add_argument(
        "--metric",
        choices=sorted(_METRIC_CONFIG),
        default="reachability",
        help="Scalar field to visualize.",
    )
    p.add_argument(
        "--threshold", type=float, default=0.0, metavar="T",
        help="Hide voxels with the selected metric below this value.",
    )
    p.add_argument(
        "--clip", action="store_true",
        help="Enable interactive clip-plane mode to slice through the volume.",
    )
    p.add_argument(
        "--no-robot", action="store_true",
        help="Hide the robot geometry (shown by default at home position).",
    )
    p.add_argument(
        "--screenshot", metavar="PATH", default=None,
        help="Save a screenshot to this path before showing the interactive window.",
    )
    p.add_argument(
        "--cmap", default="viridis", metavar="NAME",
        help="Matplotlib colormap name for the reachability values.",
    )
    args = p.parse_args()

    visualize(
        hdf5_path=args.hdf5,
        metric=args.metric,
        threshold=args.threshold,
        clip=args.clip,
        show_robot=not args.no_robot,
        screenshot=args.screenshot,
        cmap=args.cmap,
    )


if __name__ == "__main__":
    main()
