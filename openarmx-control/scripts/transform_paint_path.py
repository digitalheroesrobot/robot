#!/usr/bin/env python3
"""Transform a WORLD-frame painting path for a changed object pose and Y motion.

Input CSV columns:
    t,x,y,z,qx,qy,qz,qw,group_id

The original t column is preserved and is not used for timing. Elapsed time is
estimated from cumulative straight-line TCP path length:
    elapsed_i = cumulative_distance_i / endpoint_speed

Object displacement at each point:
    dy_i = object_speed * elapsed_i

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
    "object_y_displacement_m",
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


def calculate_new(rows, qm, qn, center, object_speed, endpoint_speed):
    """Calculate transformed path rows without performing file I/O.

    Args:
        rows: CSV-style row dictionaries containing x, y, z, qx, qy, qz, qw.
        qm: Original object quaternion in (qx, qy, qz, qw) order.
        qn: New object quaternion in (qx, qy, qz, qw) order.
        center: Fixed rotation center in WORLD coordinates, in meters.
        object_speed: Object velocity along WORLD +Y, in meters per second.
        endpoint_speed: Assumed constant TCP path speed, in meters per second.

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
        object_y_displacement = object_speed * elapsed

        relative_position = tuple(
            p_old[index] - center[index] for index in range(3)
        )
        rotated_relative = q_rotate_vector(q_delta, relative_position)
        p_new = (
            center[0] + rotated_relative[0],
            center[1] + rotated_relative[1] + object_y_displacement,
            center[2] + rotated_relative[2],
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
            "object_y_displacement_m": f"{object_y_displacement:.9f}",
        })
        previous_position = p_old

    total_time = cumulative_distance / endpoint_speed
    summary = {
        "row_count": len(output_rows),
        "total_distance_m": cumulative_distance,
        "estimated_time_s": total_time,
        "final_object_y_displacement_m": object_speed * total_time,
    }
    return output_rows, debug_rows, summary


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Transform a world-frame painting path for a changed object pose "
            "and Y motion."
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
    print(f"Object Y speed         : {args.object_speed:.6f} m/s")
    print(
        "Final object Y shift   : "
        f"{summary['final_object_y_displacement_m']:.6f} m"
    )
    print(f"Output CSV             : {output_path}")
    if args.debug_csv:
        print(f"Diagnostics CSV        : {args.debug_csv}")


if __name__ == "__main__":
    main()
