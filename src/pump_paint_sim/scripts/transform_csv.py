
import csv
import math
import argparse
from pathlib import Path


# ============================================================
# 사용자 설정
# ============================================================

# 제품의 로봇 기준 위치 (m)
PRODUCT_POSITION = (0.250201285, 0.164090295, 0.235285316)

# 제품의 로봇 기준 자세 (radian)
# 순서: roll, pitch, yaw
PRODUCT_RPY = (0.681377, -0.309098, 1.007404)

# 입력 CSV의 위치 단위
# mm -> m : 0.001
CSV_POSITION_SCALE = 0.001


# ============================================================
# Quaternion 계산 함수
# Quaternion 순서: (qx, qy, qz, qw)
# ============================================================

def quaternion_from_rpy(roll, pitch, yaw):
    """
    RPY (radian)를 quaternion으로 변환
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
    Quaternion 곱셈: q1 * q2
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
    Quaternion 정규화
    """
    norm = math.sqrt(sum(v*v for v in q))

    if norm < 1e-12:
        raise ValueError("Quaternion의 크기가 0에 가깝습니다.")

    return tuple(v / norm for v in q)


def rotate_vector(q, vector):
    """
    Quaternion으로 3차원 벡터 회전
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
# 제품 자세 설정
# ============================================================

def get_product_quaternion():

    roll, pitch, yaw = PRODUCT_RPY

    return normalize_quaternion(
        quaternion_from_rpy(roll, pitch, yaw)
    )


Q_BODY_PRODUCT = get_product_quaternion()


# ============================================================
# CSV 좌표 변환
# ============================================================

def transform_position(x, y, z):
    """
    CSV 위치를 제품 좌표계에서 로봇 좌표계로 변환

    입력: CSV 위치 (mm)
    출력: 로봇 위치 (m)
    """

    # mm -> m
    p_product = (
        float(x) * CSV_POSITION_SCALE,
        float(y) * CSV_POSITION_SCALE,
        float(z) * CSV_POSITION_SCALE
    )

    # 제품 자세에 따른 회전
    rotated = rotate_vector(Q_BODY_PRODUCT, p_product)

    # 제품의 로봇 기준 위치를 더함
    return (
        rotated[0] + PRODUCT_POSITION[0],
        rotated[1] + PRODUCT_POSITION[1],
        rotated[2] + PRODUCT_POSITION[2]
    )


def transform_orientation(qx, qy, qz, qw):
    """
    CSV Quaternion을 로봇 좌표계 Quaternion으로 변환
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
# CSV 파일 변환 및 저장
# ============================================================

def convert_csv(input_file, output_file):

    required_columns = [
        "t", "x", "y", "z",
        "qx", "qy", "qz", "qw",
        "group_id"
    ]

    converted_count = 0

    with open(input_file, "r", newline="", encoding="utf-8-sig") as infile:

        # CSV 구분자 자동 확인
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
            raise ValueError("CSV 파일에 헤더가 없습니다.")

        missing = [
            col for col in required_columns
            if col not in reader.fieldnames
        ]

        if missing:
            raise ValueError(
                f"CSV에 필요한 열이 없습니다: {missing}"
            )

        # 원래 열 순서와 열 이름 유지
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
                    # 위치 변환
                    x, y, z = transform_position(
                        row["x"],
                        row["y"],
                        row["z"]
                    )

                    # 자세 변환
                    qx, qy, qz, qw = transform_orientation(
                        row["qx"],
                        row["qy"],
                        row["qz"],
                        row["qw"]
                    )

                    # 변환 결과 반영
                    row["x"] = f"{x:.9f}"
                    row["y"] = f"{y:.9f}"
                    row["z"] = f"{z:.9f}"

                    row["qx"] = f"{qx:.9f}"
                    row["qy"] = f"{qy:.9f}"
                    row["qz"] = f"{qz:.9f}"
                    row["qw"] = f"{qw:.9f}"

                    # t, group_id 등 나머지 열은 그대로 유지
                    writer.writerow(row)

                    converted_count += 1

                except (ValueError, TypeError, KeyError) as error:
                    raise ValueError(
                        f"{line_number}번째 행 변환 오류: {error}"
                    ) from error

    print("===================================")
    print("CSV 좌표 변환 완료")
    print(f"입력 파일 : {input_file}")
    print(f"출력 파일 : {output_file}")
    print(f"변환 행 수: {converted_count}")
    print("===================================")


# ============================================================
# 프로그램 실행
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="제품 좌표계 CSV를 로봇 좌표계 CSV로 변환"
    )

    parser.add_argument(
        "input",
        help="입력 CSV 파일 경로"
    )

    parser.add_argument(
        "-o", "--output",
        default=None,
        help="출력 CSV 파일 경로"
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

