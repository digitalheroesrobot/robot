"""Strict, side-effect-free reader for generated TCP trajectory CSV files."""

import csv
import math
from dataclasses import dataclass
from pathlib import Path

EXPECTED_COLUMNS = (
    "t", "x", "y", "z", "qx", "qy", "qz", "qw", "group_id"
)


@dataclass(frozen=True)
class TrajectoryPoint:
    t: float
    x: float
    y: float
    z: float
    qx: float
    qy: float
    qz: float
    qw: float
    group_id: int


@dataclass(frozen=True)
class Trajectory:
    path: Path
    points: tuple

    @property
    def duration(self):
        if len(self.points) < 2:
            return 0.0
        return self.points[-1].t - self.points[0].t


def load_trajectory(path):
    """Load and validate CSV data; this function never sends robot commands."""
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")

    points = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != EXPECTED_COLUMNS:
            raise ValueError(
                "CSV header must be exactly: " + ",".join(EXPECTED_COLUMNS)
            )

        previous_t = None
        for line_number, row in enumerate(reader, start=2):
            try:
                values = {
                    name: float(row[name])
                    for name in EXPECTED_COLUMNS[:-1]
                }
                group_id = int(row["group_id"])
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(
                    f"Invalid numeric value at CSV line {line_number}: {exc}"
                ) from exc

            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(
                    f"Non-finite numeric value at CSV line {line_number}."
                )
            if previous_t is not None and values["t"] <= previous_t:
                raise ValueError(
                    f"Time t must increase strictly; error at line {line_number}."
                )

            quaternion_norm = math.sqrt(sum(
                values[key] ** 2 for key in ("qx", "qy", "qz", "qw")
            ))
            if quaternion_norm < 1e-9:
                raise ValueError(
                    f"Quaternion has zero length at CSV line {line_number}."
                )

            points.append(TrajectoryPoint(**values, group_id=group_id))
            previous_t = values["t"]

    if len(points) < 2:
        raise ValueError("Trajectory must contain at least two data rows.")

    return Trajectory(csv_path, tuple(points))
