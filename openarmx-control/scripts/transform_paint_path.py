#!/usr/bin/env python3
"""Transform a WORLD-frame painting path for object orientation and 3D motion.

The live object position is intentionally not applied. The source CSV already
contains the reference object's initial position and orientation.

Input CSV columns:
    t,x,y,z,qx,qy,qz,qw,group_id

The original t column is preserved and is not used for timing. Elapsed time is
estimated from cumulative straight-line TCP path length:
    elapsed_i = cumulative_distance_i / endpoint_speed

Object displacement at each point:
    dxyz_i = object_velocity_xyz * elapsed_i

Quaternion convention: (qx, qy, qz, qw), Hamilton product.
"""

import argparse
import csv
import math
from pathlib import Path


REQUIRED_COLUMNS = ("x", "y", "z", "qx", "qy", "qz", "qw")
DEBUG_FIELDS = (
    "row_index",
    "group_id",
    "path_distance_m",
    "estimated_elapsed_s",
    "object_x_displacement_m",
    "object_y_displacement_m",
    "object_z_displacement_m",
)


def q_normalize(q):
    """Return a normalized quaternion in (x, y, z, w) order."""
    n = math.sqrt(sum(v * v for v in q))
    if n < 1e-12:
        raise ValueError("Quaternion norm is zero.")
    return tuple(v / n for v in q)


def q_conjugate(q):
    """Return the conjugate of a quaternion in (x, y, z, w) order."""
    x, y, z, w = q
    return (-x, -y, -z, w)


def q_multiply(a, b):
    """Return the Hamilton product of two (x, y, z, w) quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def q_rotate_vector(q, p):
    """Rotate a 3D vector by quaternion q."""
    q = q_normalize(q)
    p_q = (p[0], p[1], p[2], 0.0)
    rotated = q_multiply(q_multiply(q, p_q), q_conjugate(q))
    return (rotated[0], rotated[1], rotated[2])


def calculate_new(rows, qm, qn, center, object_speed, endpoint_speed,
                  new_position=None, object_velocity=None):
    """Calculate transformed path rows without performing file I/O.

    Args:
        rows: CSV-style row dictionaries containing x, y, z, qx, qy, qz, qw.
        qm: Original object quaternion in (qx, qy, qz, qw) order.
        qn: New object quaternion in (qx, qy, qz, qw) order.
        center: Fixed rotation center in WORLD coordinates, in meters.
        object_speed: Legacy WORLD +Y velocity in meters per second.
        endpoint_speed: Assumed constant TCP path speed, in meters per second.
        new_position: Deprecated compatibility argument; intentionally ignored.
        object_velocity: WORLD-frame (vx, vy, vz) in meters per second.

    Returns:
        A tuple containing:
            output_rows: Transformed row dictionaries. Non-pose columns are kept.
            debug_rows: Per-row path distance, estimated time, and Y displacement.
            summary: Total distance, estimated execution time, and final Y shift.

    Distance is accumulated between every adjacent CSV row, including rows
    belonging to different group_id values.
    """
    if endpoint_speed <= 0.0:
        raise ValueError("endpoint_speed must be greater than zero.")

    qm = q_normalize(tuple(float(value) for value in qm))
    qn = q_normalize(tuple(float(value) for value in qn))
    center = tuple(float(value) for value in center)
    if len(center) != 3:
        raise ValueError("center must contain exactly three values.")

    q_delta = q_normalize(q_multiply(qn, q_conjugate(qm)))
    # Keep the original CSV reference position fixed; live position is not used.
    velocity = (
        tuple(float(value) for value in object_velocity)
        if object_velocity is not None
        else (0.0, float(object_speed), 0.0)
    )
    if len(velocity) != 3 or not all(math.isfinite(value) for value in velocity):
        raise ValueError("object_velocity must contain three finite values.")

    output_rows = []
    debug_rows = []
    previous_position = None
    cumulative_distance = 0.0

    for row_number, row in enumerate(rows, start=1):
        try:
            p_old = (
                float(row["x"]),
                float(row["y"]),
                float(row["z"]),
            )
            q_old = q_normalize((
                float(row["qx"]),
                float(row["qy"]),
                float(row["qz"]),
                float(row["qw"]),
            ))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid numeric value in CSV data row {row_number}: {exc}"
            ) from exc

        if previous_position is not None:
            segment_length = math.sqrt(sum(
                (p_old[index] - previous_position[index]) ** 2
                for index in range(3)
            ))
            cumulative_distance += segment_length

        elapsed = cumulative_distance / endpoint_speed
        object_displacement = tuple(value * elapsed for value in velocity)

        relative_position = tuple(
            p_old[index] - center[index] for index in range(3)
        )
        rotated_relative = q_rotate_vector(q_delta, relative_position)
        p_new = tuple(
            center[index] + rotated_relative[index] + object_displacement[index]
            for index in range(3)
        )

        q_new_tool = q_normalize(q_multiply(q_delta, q_old))

        new_row = dict(row)
        new_row["x"] = f"{p_new[0]:.9f}"
        new_row["y"] = f"{p_new[1]:.9f}"
        new_row["z"] = f"{p_new[2]:.9f}"
        new_row["qx"] = f"{q_new_tool[0]:.9f}"
        new_row["qy"] = f"{q_new_tool[1]:.9f}"
        new_row["qz"] = f"{q_new_tool[2]:.9f}"
        new_row["qw"] = f"{q_new_tool[3]:.9f}"
        output_rows.append(new_row)

        debug_rows.append({
            "row_index": row_number,
            "group_id": row.get("group_id", ""),
            "path_distance_m": f"{cumulative_distance:.9f}",
            "estimated_elapsed_s": f"{elapsed:.9f}",
            "object_x_displacement_m": f"{object_displacement[0]:.9f}",
            "object_y_displacement_m": f"{object_displacement[1]:.9f}",
            "object_z_displacement_m": f"{object_displacement[2]:.9f}",
        })
        previous_position = p_old

    total_time = cumulative_distance / endpoint_speed
    summary = {
        "row_count": len(output_rows),
        "total_distance_m": cumulative_distance,
        "estimated_time_s": total_time,
        "final_object_x_displacement_m": velocity[0] * total_time,
        "final_object_y_displacement_m": velocity[1] * total_time,
        "final_object_z_displacement_m": velocity[2] * total_time,
    }
    return output_rows, debug_rows, summary


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Transform a world-frame painting path for a changed object pose "
            "and 3D motion."
        )
    )
    parser.add_argument("--input", required=True, help="Input path CSV")
    parser.add_argument("--output", required=True, help="Output transformed CSV")
    parser.add_argument(
        "--qm",
        nargs=4,
        type=float,
        required=True,
        metavar=("QXM", "QYM", "QZM", "QWM"),
        help="Original object quaternion (qx qy qz qw)",
    )
    parser.add_argument(
        "--qn",
        nargs=4,
        type=float,
        required=True,
        metavar=("QXN", "QYN", "QZN", "QWN"),
        help="New object quaternion (qx qy qz qw)",
    )
    parser.add_argument(
        "--center",
        nargs=3,
        type=float,
        required=True,
        metavar=("CX", "CY", "CZ"),
        help="Object rotation center in WORLD coordinates (meters)",
    )
    parser.add_argument(
        "--new-position",
        nargs=3,
        type=float,
        default=None,
        metavar=("XN", "YN", "ZN"),
        help="Deprecated compatibility option; accepted but intentionally ignored",
    )
    parser.add_argument(
        "--object-velocity",
        nargs=3,
        type=float,
        default=None,
        metavar=("VX", "VY", "VZ"),
        help="Object velocity in WORLD coordinates (m/s)",
    )
    parser.add_argument(
        "--object-speed",
        type=float,
        required=True,
        help="Object velocity along WORLD +Y in m/s; negative values mean -Y",
    )
    parser.add_argument(
        "--endpoint-speed",
        type=float,
        required=True,
        help="Assumed constant robot TCP path speed in m/s (must be > 0)",
    )
    parser.add_argument(
        "--debug-csv",
        default=None,
        help=(
            "Optional diagnostics CSV with cumulative distance, estimated "
            "time, and object Y displacement"
        ),
    )
    return parser.parse_args()


def main():
    """Handle command-line arguments and CSV file input/output."""
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    if not input_path.is_file():
        raise SystemExit(f"Input CSV not found: {input_path}")

    with input_path.open("r", newline="", encoding="utf-8-sig") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames is None:
            raise SystemExit("Input CSV has no header.")

        fieldnames = list(reader.fieldnames)
        missing_columns = [
            column for column in REQUIRED_COLUMNS if column not in fieldnames
        ]
        if missing_columns:
            raise SystemExit(
                "Missing required CSV columns: " + ", ".join(missing_columns)
            )
        rows = list(reader)

    if not rows:
        raise SystemExit("Input CSV contains no data rows.")

    try:
        output_rows, debug_rows, summary = calculate_new(
            rows=rows,
            qm=args.qm,
            qn=args.qn,
            center=args.center,
            object_speed=args.object_speed,
            endpoint_speed=args.endpoint_speed,
            new_position=args.new_position,
            object_velocity=args.object_velocity,
        )
    except (TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    if args.debug_csv:
        debug_path = Path(args.debug_csv)
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        with debug_path.open("w", newline="", encoding="utf-8") as debug_file:
            writer = csv.DictWriter(debug_file, fieldnames=DEBUG_FIELDS)
            writer.writeheader()
            writer.writerows(debug_rows)

    print(f"Input rows             : {summary['row_count']}")
    print(f"Total estimated path   : {summary['total_distance_m']:.6f} m")
    print(f"Endpoint speed         : {args.endpoint_speed:.6f} m/s")
    print(f"Estimated execution    : {summary['estimated_time_s']:.6f} s")
    velocity = args.object_velocity or (0.0, args.object_speed, 0.0)
    print(
        "Object velocity        : "
        f"({velocity[0]:.6f}, {velocity[1]:.6f}, {velocity[2]:.6f}) m/s"
    )
    print(
        "Final object displacement: "
        f"({summary['final_object_x_displacement_m']:.6f}, "
        f"{summary['final_object_y_displacement_m']:.6f}, "
        f"{summary['final_object_z_displacement_m']:.6f}) m"
    )
    print(f"Output CSV             : {output_path}")
    if args.debug_csv:
        print(f"Diagnostics CSV        : {args.debug_csv}")


if __name__ == "__main__":
    main()
