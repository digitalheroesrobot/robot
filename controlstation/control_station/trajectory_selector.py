"""Select pre-generated painting paths by relative product orientation."""

import math
import re
from pathlib import Path


def relative_rpy_xyz_degrees(reference_xyzw, current_xyzw):
    """Return current orientation relative to reference using XYZ Euler angles."""
    def normalized(values):
        if len(values) != 4:
            raise ValueError("Quaternion must contain four XYZW values.")
        quaternion = tuple(float(value) for value in values)
        if not all(math.isfinite(value) for value in quaternion):
            raise ValueError("Quaternion contains a non-finite value.")
        norm = math.sqrt(sum(value * value for value in quaternion))
        if norm < 1e-8:
            raise ValueError("Quaternion norm is zero.")
        return tuple(value / norm for value in quaternion)

    rx, ry, rz, rw = normalized(reference_xyzw)
    cx, cy, cz, cw = normalized(current_xyzw)

    # q_relative = conjugate(q_reference) * q_current
    x = rw * cx - rx * cw - ry * cz + rz * cy
    y = rw * cy + rx * cz - ry * cw - rz * cx
    z = rw * cz - rx * cy + ry * cx - rz * cw
    w = rw * cw + rx * cx + ry * cy + rz * cz
    relative = normalized((x, y, z, w))
    x, y, z, w = relative

    sin_pitch = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(sin_pitch)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return tuple(math.degrees(value) for value in (roll, pitch, yaw))


def _filename_angle(value):
    return -float(value[1:]) if value.startswith("_") else float(value)


def _wrapped_error(target, candidate):
    return abs((target - candidate + 180.0) % 360.0 - 180.0)


def select_nearest_trajectory(directory, prefix, relative_rpy, max_axis_error=3.0):
    """Choose the closest matching CSV, enforcing the error limit on every axis."""
    directory = Path(directory)
    if len(relative_rpy) != 3:
        raise ValueError("Relative RPY must contain three values.")
    target = tuple(float(value) for value in relative_rpy)
    if not all(math.isfinite(value) for value in target):
        raise ValueError("Relative RPY contains a non-finite value.")

    number = r"(_?\\d+(?:\\.\\d+)?)"
    pattern = re.compile(
        rf"^{re.escape(str(prefix))}_r{number}_p{number}_y{number}\\.csv$"
    )
    candidates = []
    for path in directory.glob("*.csv"):
        match = pattern.match(path.name)
        if match is None:
            continue
        angles = tuple(_filename_angle(match.group(index)) for index in (1, 2, 3))
        errors = tuple(_wrapped_error(target[i], angles[i]) for i in range(3))
        if all(error <= max_axis_error + 1e-9 for error in errors):
            score = sum(error * error for error in errors)
            candidates.append((score, max(errors), path.name, path, angles, errors))

    if not candidates:
        raise FileNotFoundError(
            f"No {prefix}_r*_p*_y*.csv is within {max_axis_error:.3f} degrees "
            f"of relative RPY ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})."
        )

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    _, _, _, selected, angles, errors = candidates[0]
    if not selected.is_file() or selected.stat().st_size == 0:
        raise ValueError(f"Selected trajectory is missing or empty: {selected}")
    return selected, angles, errors
