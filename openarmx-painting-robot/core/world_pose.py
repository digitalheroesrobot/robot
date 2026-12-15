"""World-frame pose transforms for the STEP CAD product."""

from __future__ import annotations

import math

import numpy as np


def world_rpy_to_rotation_matrix(roll_pitch_yaw_deg):
    """Return the absolute World-frame ZYX rotation used by Control Station.

    The convention is R_world = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    Angles are supplied in degrees.
    """
    rpy = np.asarray(roll_pitch_yaw_deg, dtype=np.float64)
    if rpy.shape != (3,) or not np.all(np.isfinite(rpy)):
        raise ValueError("World Roll, Pitch and Yaw must be three finite values.")

    roll, pitch, yaw = np.radians(rpy)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cr, -sr],
        [0.0, sr, cr],
    ], dtype=np.float64)
    ry = np.array([
        [cp, 0.0, sp],
        [0.0, 1.0, 0.0],
        [-sp, 0.0, cp],
    ], dtype=np.float64)
    rz = np.array([
        [cy, -sy, 0.0],
        [sy, cy, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    return rz @ ry @ rx


def build_cad_to_world_transform(roll_pitch_yaw_deg, cad_origin_world_xyz):
    """Build CAD-to-World transform while keeping the STEP origin fixed.

    The STEP CAD origin (0, 0, 0) maps to cad_origin_world_xyz. Rotation is
    about that origin and is expressed around the fixed World X/Y/Z axes.
    """
    position = np.asarray(cad_origin_world_xyz, dtype=np.float64)
    if position.shape != (3,) or not np.all(np.isfinite(position)):
        raise ValueError("STEP CAD origin World position must be three finite values.")

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = world_rpy_to_rotation_matrix(roll_pitch_yaw_deg)
    transform[:3, 3] = position
    return transform
