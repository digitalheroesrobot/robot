#!/usr/bin/env python3
"""Generate position-only OpenArmX reachability maps from joint-space samples."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.stats import qmc


ROBOT_CONFIG = {
    "robot1": {
        "xacro": "openarmx_description/urdf/robot/v10.urdf.xacro",
        "base": "openarmx_body_link0",
        "tcp": "openarmx_left_hand_tcp",
        "joints": [f"openarmx_left_joint{i}" for i in range(1, 8)],
        "mappings": {
            "arm_type": "v10", "bimanual": "true",
            "use_fake_hardware": "true", "ros2_control": "true",
            "can_fd": "false", "control_mode": "mit",
            "left_can_interface": "can1",
            "xyz": "0.940 0.655 0.800",
            "rpy": "0 0 3.141592653589793",
        },
    },
    "robot2": {
        "xacro": "openarmx_description/urdf/robot/robot2_v10_1.urdf.xacro",
        "base": "openarmx_robot2_body_link0",
        "tcp": "openarmx_robot2_left_hand_tcp",
        "joints": [f"openarmx_robot2_left_joint{i}" for i in range(1, 8)],
        "mappings": {},
    },
    "robot3": {
        "xacro": "openarmx_description/urdf/robot/robot3_v10_1.urdf.xacro",
        "base": "openarmx_robot3_body_link0",
        "tcp": "openarmx_robot3_left_hand_tcp",
        "joints": [f"openarmx_robot3_left_joint{i}" for i in range(1, 8)],
        "mappings": {},
    },
}


def rpy_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def origin_matrix(element):
    xyz = [0.0, 0.0, 0.0] if element is None else [
        float(v) for v in element.get("xyz", "0 0 0").split()
    ]
    rpy = [0.0, 0.0, 0.0] if element is None else [
        float(v) for v in element.get("rpy", "0 0 0").split()
    ]
    if len(xyz) != 3 or len(rpy) != 3:
        raise ValueError("URDF joint origin must contain three XYZ and RPY values.")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rpy_matrix(*rpy)
    transform[:3, 3] = xyz
    return transform


def parse_chain(urdf_xml, base_link, tcp_link, expected_joint_names):
    root = ET.fromstring(urdf_xml)
    parent_joint = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent")
        child = joint.find("child")
        if parent is not None and child is not None:
            parent_joint[child.get("link")] = joint

    reverse_chain = []
    current = tcp_link
    while current != base_link:
        joint = parent_joint.get(current)
        if joint is None:
            raise ValueError(
                f"No URDF chain from base '{base_link}' to TCP '{tcp_link}'. "
                f"Stopped at link '{current}'."
            )
        reverse_chain.append(joint)
        current = joint.find("parent").get("link")

    chain = list(reversed(reverse_chain))
    active = [
        j.get("name") for j in chain
        if j.get("type") in ("revolute", "continuous")
    ]
    if active != expected_joint_names:
        raise ValueError(
            "Base-to-TCP chain mismatch. "
            f"Expected {expected_joint_names}; found {active}. "
            "Check the selected TCP and URDF."
        )

    parsed, limits = [], []
    for joint in chain:
        kind = joint.get("type")
        axis_element = joint.find("axis")
        axis_text = axis_element.get("xyz", "1 0 0") if axis_element is not None else "1 0 0"
        axis = np.asarray([float(v) for v in axis_text.split()], dtype=np.float64)
        if axis.shape != (3,) or np.linalg.norm(axis) < 1e-12:
            raise ValueError(f"Invalid axis on joint {joint.get('name')}.")
        axis /= np.linalg.norm(axis)
        item = {
            "name": joint.get("name"), "type": kind,
            "origin": origin_matrix(joint.find("origin")), "axis": axis,
        }
        if kind in ("revolute", "continuous"):
            limit = joint.find("limit")
            if kind == "continuous":
                lower, upper = -math.pi, math.pi
            elif limit is not None and limit.get("lower") is not None and limit.get("upper") is not None:
                lower, upper = float(limit.get("lower")), float(limit.get("upper"))
            else:
                raise ValueError(f"Joint {joint.get('name')} has no finite URDF position limits.")
            if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
                raise ValueError(f"Invalid limits for joint {joint.get('name')}.")
            item["sample_index"] = len(limits)
            limits.append((lower, upper))
        elif kind != "fixed":
            raise ValueError(f"Unsupported chain joint type: {kind} ({joint.get('name')}).")
        parsed.append(item)
    return parsed, np.asarray(limits, dtype=np.float64)


def axis_angle_batch(axis, angles):
    x, y, z = axis
    skew = np.array([
        [0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0],
    ], dtype=np.float64)
    rotation = (
        np.eye(3)[None, :, :]
        + np.sin(angles)[:, None, None] * skew
        + (1.0 - np.cos(angles))[:, None, None] * (skew @ skew)
    )
    result = np.zeros((len(angles), 4, 4), dtype=np.float64)
    result[:, :3, :3] = rotation
    result[:, 3, 3] = 1.0
    return result


def batch_forward_kinematics(samples, chain, batch_size):
    positions = []
    for start in range(0, len(samples), batch_size):
        values = samples[start:start + batch_size]
        transforms = np.broadcast_to(
            np.eye(4, dtype=np.float64), (len(values), 4, 4)
        ).copy()
        for joint in chain:
            transforms = transforms @ joint["origin"]
            if joint["type"] in ("revolute", "continuous"):
                transforms = transforms @ axis_angle_batch(
                    joint["axis"], values[:, joint["sample_index"]]
                )
        positions.append(transforms[:, :3, 3].copy())
    return np.concatenate(positions, axis=0)


def expand_xacro(workspace_root, config):
    try:
        import xacro
    except ImportError as error:
        raise RuntimeError(
            "ROS 2 Xacro is unavailable. Source /opt/ros/humble/setup.bash "
            "and install/setup.bash before running this script."
        ) from error
    path = workspace_root / config["xacro"]
    if not path.is_file():
        raise FileNotFoundError(f"Robot Xacro file not found: {path}")
    document = xacro.process_file(str(path), mappings=config["mappings"])
    return document.toxml(), path


def generate_robot_map(robot_name, workspace_root, output_dir, voxel_size,
                       sample_count, batch_size, seed):
    config = ROBOT_CONFIG[robot_name]
    urdf_xml, xacro_path = expand_xacro(workspace_root, config)
    chain, limits = parse_chain(
        urdf_xml, config["base"], config["tcp"], config["joints"]
    )
    sampler = qmc.Sobol(d=7, scramble=True, seed=seed)
    exponent = int(math.log2(sample_count))
    if sample_count == 2 ** exponent:
        unit_samples = sampler.random_base2(m=exponent)
    else:
        unit_samples = sampler.random(n=sample_count)
    joint_samples = qmc.scale(unit_samples, limits[:, 0], limits[:, 1])
    points = batch_forward_kinematics(joint_samples, chain, batch_size)
    if not np.isfinite(points).all():
        raise RuntimeError(f"{robot_name}: FK generated non-finite TCP positions.")

    origin = np.floor(points.min(axis=0) / voxel_size) * voxel_size
    voxel_indices = np.floor((points - origin) / voxel_size).astype(np.int32)
    occupied, counts = np.unique(voxel_indices, axis=0, return_counts=True)
    digest = hashlib.sha256(urdf_xml.encode("utf-8")).hexdigest()
    metadata = {
        "schema_version": 1, "robot": robot_name,
        "base_frame": config["base"], "tcp_link": config["tcp"],
        "joint_names": config["joints"], "joint_limits_rad": limits.tolist(),
        "voxel_size_m": float(voxel_size),
        "sample_method": "scrambled_sobol_uniform_joint_space",
        "sample_count": int(sample_count), "seed": int(seed),
        "occupied_voxel_count": int(len(occupied)),
        "urdf_sha256": digest,
        "xacro_path": str(xacro_path.relative_to(workspace_root)),
        "position_only": True, "orientation_checked": False,
        "collision_checked": False, "path_continuity_checked": False,
        "interpretation": (
            "A voxel is occupied when at least one sampled FK point lands in it. "
            "This is an estimate, not proof that every point in the voxel is reachable."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{robot_name}_position_map.npz"
    np.savez_compressed(
        output_path, voxel_indices=occupied.astype(np.int32),
        sample_counts=counts.astype(np.uint32), origin=origin.astype(np.float64),
        voxel_size=np.asarray(voxel_size, dtype=np.float64),
        bounds_min=points.min(axis=0), bounds_max=points.max(axis=0),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )
    print(
        f"[{robot_name.upper()}] samples={sample_count:,} "
        f"occupied_voxels={len(occupied):,} voxel={voxel_size * 1000:.1f} mm "
        f"saved={output_path}"
    )
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Generate legacy position-only FK maps. Strict paintability maps must use moveit_paintability_validator.py."
    )
    parser.add_argument(
        "--allow-position-only", action="store_true",
        help="Explicitly allow the legacy position-only generator; this does not apply strict paintability criteria.",
    )
    parser.add_argument("--robot", choices=["robot1", "robot2", "robot3", "all"], default="all")
    parser.add_argument(
        "--workspace-root", type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path.home() / ".local/share/OpenArmXControlStation/reachability_maps",
    )
    parser.add_argument("--voxel-size", type=float, default=0.02)
    parser.add_argument("--samples", type=int, default=524288)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if not args.allow_position_only:
        parser.error(
            "This legacy generator does not check orientation, IK, joint margins, "
            "singularity, spray geometry, collision, or path continuity. "
            "Use moveit_paintability_validator.py with --output-npz for strict maps, "
            "or pass --allow-position-only only when you explicitly want the old estimate."
        )
    if not math.isfinite(args.voxel_size) or not 0.002 <= args.voxel_size <= 0.10:
        parser.error("--voxel-size must be between 0.002 and 0.10 meters.")
    if args.samples < 1024:
        parser.error("--samples must be at least 1024.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    workspace_root = args.workspace_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    robots = list(ROBOT_CONFIG) if args.robot == "all" else [args.robot]
    results = {}
    for name in robots:
        results[name] = generate_robot_map(
            name, workspace_root, output_dir, args.voxel_size,
            args.samples, args.batch_size, args.seed,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] Metadata saved: {output_dir / 'metadata.json'}")
    print("[NOTICE] Position-only sampled estimate; not a paintability guarantee.")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[REACHABILITY_MAP_ERROR] {error}", file=sys.stderr)
        raise
