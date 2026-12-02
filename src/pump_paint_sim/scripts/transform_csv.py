
import csv
import math
import argparse
from pathlib import Path


# ============================================================
# User settings
# ============================================================

# Product position relative to the robot (m)
PRODUCT_POSITION = (0.250201285, 0.164090295, 0.235285316)

# Product orientation relative to the robot (radian)
# Order: roll, pitch, yaw
PRODUCT_RPY = (0.681377, -0.309098, 1.007404)

# Position unit in the input CSV
# mm -> m : 0.001
CSV_POSITION_SCALE = 0.001


# ============================================================
# Quaternion calculation functions
# Quaternion order: (qx, qy, qz, qw)
# ============================================================

def quaternion_from_rpy(roll, pitch, yaw):
    """
    Convert RPY angles (radians) to a quaternion
    """
    cr = math.cos(roll / 2.0)
    sr = math.sin(roll / 2.0)

    cp = math.cos(pitch / 2.0)
    sp = math.sin(pitch / 2.0)

    cy = math.cos(yaw / 2.0)
    sy = math.sin(yaw / 2.0)

    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy

    return (qx, qy, qz, qw)


def quaternion_multiply(q1, q2):
    """
    Quaternion multiplication: q1 * q2
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2

    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2

    return (x, y, z, w)


def normalize_quaternion(q):
    """
    Normalize the quaternion
    """
    norm = math.sqrt(sum(v*v for v in q))

    if norm < 1e-12:
        raise ValueError("The quaternion magnitude is close to zero.")

    return tuple(v / norm for v in q)


def rotate_vector(q, vector):
    """
    Rotate a 3D vector using a quaternion
    """
    qx, qy, qz, qw = q
    vx, vy, vz = vector

    # q * v * q_conjugate
    tx = 2.0 * (qy*vz - qz*vy)
    ty = 2.0 * (qz*vx - qx*vz)
    tz = 2.0 * (qx*vy - qy*vx)

    rx = vx + qw*tx + (qy*tz - qz*ty)
    ry = vy + qw*ty + (qz*tx - qx*tz)
    rz = vz + qw*tz + (qx*ty - qy*tx)

    return (rx, ry, rz)


# ============================================================
# Product orientation settings
# ============================================================

def get_product_quaternion():

    roll, pitch, yaw = PRODUCT_RPY

    return normalize_quaternion(
        quaternion_from_rpy(roll, pitch, yaw)
    )


Q_BODY_PRODUCT = get_product_quaternion()


# ============================================================
# CSV coordinate transformation
# ============================================================

def transform_position(x, y, z):
    """
    Transform CSV positions from the product frame to the robot frame

    Input: CSV position (mm)
    Output: Robot position (m)
    """

    # mm -> m
    p_product = (
        float(x) * CSV_POSITION_SCALE,
        float(y) * CSV_POSITION_SCALE,
        float(z) * CSV_POSITION_SCALE
    )

    # Rotation according to the product orientation
    rotated = rotate_vector(Q_BODY_PRODUCT, p_product)

    # Add the product position relative to the robot
    return (
        rotated[0] + PRODUCT_POSITION[0],
        rotated[1] + PRODUCT_POSITION[1],
        rotated[2] + PRODUCT_POSITION[2]
    )


def transform_orientation(qx, qy, qz, qw):
    """
    Transform the CSV quaternion into the robot-frame quaternion
    """

    q_product_tool = normalize_quaternion((
        float(qx),
        float(qy),
        float(qz),
        float(qw)
    ))

    # Q_robot_tool = Q_robot_product * Q_product_tool
    q_robot_tool = quaternion_multiply(
        Q_BODY_PRODUCT,
        q_product_tool
    )

    return normalize_quaternion(q_robot_tool)


# ============================================================
# Transform and save the CSV file
# ============================================================

def convert_csv(input_file, output_file):

    required_columns = [
        "t", "x", "y", "z",
        "qx", "qy", "qz", "qw",
        "group_id"
    ]

    converted_count = 0

    with open(input_file, "r", newline="", encoding="utf-8-sig") as infile:

        # Automatically detect the CSV delimiter
        sample = infile.read(4096)
        infile.seek(0)

        try:
            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t"
            )
        except csv.Error:
            dialect = csv.excel

        reader = csv.DictReader(infile, dialect=dialect)

        if reader.fieldnames is None:
            raise ValueError("The CSV file has no header.")

        missing = [
            col for col in required_columns
            if col not in reader.fieldnames
        ]

        if missing:
            raise ValueError(
                f"Required CSV columns are missing: {missing}"
            )

        # Preserve the original column order and names
        fieldnames = reader.fieldnames

        with open(
            output_file,
            "w",
            newline="",
            encoding="utf-8"
        ) as outfile:

            writer = csv.DictWriter(
                outfile,
                fieldnames=fieldnames
            )

            writer.writeheader()

            for line_number, row in enumerate(reader, start=2):

                try:
                    # Transform position
                    x, y, z = transform_position(
                        row["x"],
                        row["y"],
                        row["z"]
                    )

                    # Transform orientation
                    qx, qy, qz, qw = transform_orientation(
                        row["qx"],
                        row["qy"],
                        row["qz"],
                        row["qw"]
                    )

                    # Apply the transformation result
                    row["x"] = f"{x:.9f}"
                    row["y"] = f"{y:.9f}"
                    row["z"] = f"{z:.9f}"

                    row["qx"] = f"{qx:.9f}"
                    row["qy"] = f"{qy:.9f}"
                    row["qz"] = f"{qz:.9f}"
                    row["qw"] = f"{qw:.9f}"

                    # Preserve remaining columns such as t and group_id
                    writer.writerow(row)

                    converted_count += 1

                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError(
                        f"Error transforming row {line_number}: {error}"
                    ) from error

    print("===================================")
    print("CSV coordinate transformation completed")
    print(f"Input file : {input_file}")
    print(f"Output file : {output_file}")
    print(f"Transformed row count: {converted_count}")
    print("===================================")


# ============================================================
# Run the program
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Transform a product-frame CSV into a robot-frame CSV"
    )

    parser.add_argument(
        "input",
        help="Path to the input CSV file"
    )

    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Path to the output CSV file"
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_name(
            input_path.stem + "_robot" + input_path.suffix
        )

    convert_csv(input_path, output_path)

