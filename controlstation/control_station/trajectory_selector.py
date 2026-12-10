"""Select pre-generated painting paths by relative product orientation."""

import math
import re
from pathlib import Path


remove duplicate RPY helperdef _filename_angle(value):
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

    pattern = re.compile(
        r"^(?P<prefix>.+?)"
        r"_r(?P<roll>_?\d+(?:\.\d+)?)"
        r"_p(?P<pitch>_?\d+(?:\.\d+)?)"
        r"_y(?P<yaw>_?\d+(?:\.\d+)?)\.csv$"
    )
    files = []
    for path in directory.glob("*.csv"):
        match = pattern.match(path.name)
        if match is not None:
            files.append((path, match))

    matching = [
        item for item in files
        if item[1].group("prefix") == str(prefix)
    ]
    if not matching:
        available_prefixes = {item[1].group("prefix") for item in files}
        if len(available_prefixes) == 1:
            matching = files
        elif not available_prefixes:
            raise FileNotFoundError(f"No angle-encoded trajectory CSVs found in {directory}.")
        else:
            raise FileNotFoundError(
                f"No trajectory family named {prefix!r}; available families: "
                + ", ".join(sorted(available_prefixes))
            )

    candidates = []
    for path, match in matching:
        angles = tuple(
            _filename_angle(match.group(axis))
            for axis in ("roll", "pitch", "yaw")
        )
        errors = tuple(_wrapped_error(target[i], angles[i]) for i in range(3))
        if all(error <= max_axis_error + 1e-9 for error in errors):
            score = sum(error * error for error in errors)
            candidates.append((score, max(errors), path.name, path, angles, errors))

    if not candidates:
        raise FileNotFoundError(
            f"No trajectory is within {max_axis_error:.3f} degrees "
            f"of relative RPY ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})."
        )

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    _, _, _, selected, angles, errors = candidates[0]
    if not selected.is_file() or selected.stat().st_size == 0:
        raise ValueError(f"Selected trajectory is missing or empty: {selected}")
    return selected, angles, errors
