"""World-to-robot product pose conversion for parameter comparison displays."""

import math


def _rpy_to_quaternion(roll, pitch, yaw):
    half_roll, half_pitch, half_yaw = (
        math.radians(value) * 0.5 for value in (roll, pitch, yaw)
    )
    cr, sr = math.cos(half_roll), math.sin(half_roll)
    cp, sp = math.cos(half_pitch), math.sin(half_pitch)
    cy, sy = math.cos(half_yaw), math.sin(half_yaw)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


def _quaternion_multiply(left, right):
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return (
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    )


def _rotate_vector(quaternion, vector):
    x, y, z, w = quaternion
    vx, vy, vz = vector
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + y * tz - z * ty,
        vy + w * ty + z * tx - x * tz,
        vz + w * tz + x * ty - y * tx,
    )


def _quaternion_to_rpy(quaternion):
    x, y, z, w = quaternion
    sin_roll_cos_pitch = 2.0 * (w * x + y * z)
    cos_roll_cos_pitch = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sin_roll_cos_pitch, cos_roll_cos_pitch)
    sin_pitch = 2.0 * (w * y - z * x)
    pitch = (
        math.copysign(math.pi / 2.0, sin_pitch)
        if abs(sin_pitch) >= 1.0 else math.asin(sin_pitch)
    )
    sin_yaw_cos_pitch = 2.0 * (w * z + x * y)
    cos_yaw_cos_pitch = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(sin_yaw_cos_pitch, cos_yaw_cos_pitch)
    return tuple(math.degrees(value) for value in (roll, pitch, yaw))


def world_pose_to_robot_base(world_position, world_rpy, base_position, base_rpy):
    """Return a World pose expressed in a robot base frame."""
    base_q = _rpy_to_quaternion(*base_rpy)
    inverse_base_q = (-base_q[0], -base_q[1], -base_q[2], base_q[3])
    delta = tuple(world_position[i] - base_position[i] for i in range(3))
    local_position = _rotate_vector(inverse_base_q, delta)
    world_q = _rpy_to_quaternion(*world_rpy)
    local_q = _quaternion_multiply(inverse_base_q, world_q)
    return local_position, _quaternion_to_rpy(local_q)


def update_world_derived_product_poses(settings):
    """Store comparison-only local poses without changing manual product poses."""
    world_position = tuple(
        float(settings.value(f"pump_paint_sim/world_product_pose/{axis}", default))
        for axis, default in (("x", 0.590), ("y", 0.005), ("z", 1.200))
    )
    world_rpy = tuple(
        float(settings.value(f"pump_paint_sim/world_product_pose/{axis}", default))
        for axis, default in (("roll", -71.85), ("pitch", -23.82), ("yaw", 180.0))
    )
    robot_bases = {
        1: (
            (0.9400, 0.6550, 0.8000),
            (0.0, 0.0, 180.0),
        ),
        2: (
            tuple(float(settings.value(f"robot2/world_pose/{axis}", default))
                  for axis, default in (("x", 0.3945), ("y", -0.5000), ("z", 0.5000))),
            tuple(float(settings.value(f"robot2/world_pose/{axis}", default))
                  for axis, default in (("roll", 0.0), ("pitch", 0.0), ("yaw", 60.0))),
        ),
        3: (
            tuple(float(settings.value(f"robot3/world_pose/{axis}", default))
                  for axis, default in (("x", 1.7000), ("y", -0.4500), ("z", 0.8000))),
            tuple(float(settings.value(f"robot3/world_pose/{axis}", default))
                  for axis, default in (("roll", 0.0), ("pitch", 0.0), ("yaw", 90.0))),
        ),
    }
    if not all(math.isfinite(value) for value in world_position + world_rpy):
        raise ValueError("World product pose contains a non-finite value.")
    for robot_number, (base_position, base_rpy) in robot_bases.items():
        local_position, local_rpy = world_pose_to_robot_base(
            world_position, world_rpy, base_position, base_rpy
        )
        prefix = f"robot{robot_number}/world_derived_product_pose"
        for axis, value in zip(("x", "y", "z"), local_position):
            settings.setValue(f"{prefix}/{axis}", value)
        for axis, value in zip(("roll", "pitch", "yaw"), local_rpy):
            settings.setValue(f"{prefix}/{axis}", value)
    settings.sync()


def world_derived_pose_text(settings, robot_number):
    """Format the comparison-only local pose for a red parameter-page label."""
    prefix = f"robot{int(robot_number)}/world_derived_product_pose"
    defaults = {
        "x": 0.0, "y": 0.0, "z": 0.0,
        "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
    }
    values = {
        key: float(settings.value(f"{prefix}/{key}", default))
        for key, default in defaults.items()
    }
    return (
        f"WORLD → ROBOT {int(robot_number)}: "
        f"XYZ=({values['x']:.6f}, {values['y']:.6f}, {values['z']:.6f}) m  |  "
        f"RPY=({values['roll']:.4f}, {values['pitch']:.4f}, "
        f"{values['yaw']:.4f})°"
    )


def robot_pose_to_world(local_position, local_rpy, base_position, base_rpy):
    """Return a robot-base product pose expressed in the World frame."""
    base_q = _rpy_to_quaternion(*base_rpy)
    world_offset = _rotate_vector(base_q, local_position)
    world_position = tuple(
        base_position[index] + world_offset[index] for index in range(3)
    )
    local_q = _rpy_to_quaternion(*local_rpy)
    world_q = _quaternion_multiply(base_q, local_q)
    return world_position, _quaternion_to_rpy(world_q)


def robot_product_pose_world_text(settings, robot_number):
    """Format the selected robot's local product pose converted into World."""
    robot_number = int(robot_number)
    local_prefix = (
        "pump_paint_sim/product_pose" if robot_number == 1
        else f"robot{robot_number}/product_pose"
    )
    local_defaults = {
        "x": 0.35 if robot_number == 1 else 0.12,
        "y": 0.65 if robot_number == 1 else 0.725,
        "z": 0.40 if robot_number == 1 else 0.44,
        "roll": -71.85 if robot_number == 1 else 118.83,
        "pitch": -23.82 if robot_number == 1 else 16.25,
        "yaw": 0.0 if robot_number == 1 else -93.64,
    }
    local_position = tuple(
        float(settings.value(f"{local_prefix}/{axis}", local_defaults[axis]))
        for axis in ("x", "y", "z")
    )
    local_rpy = tuple(
        float(settings.value(f"{local_prefix}/{axis}", local_defaults[axis]))
        for axis in ("roll", "pitch", "yaw")
    )
    base_defaults = {
        1: ((0.9400, 0.6550, 0.8000), (0.0, 0.0, 180.0)),
        2: ((0.3945, -0.5000, 0.5000), (0.0, 0.0, 60.0)),
        3: ((1.7000, -0.4500, 0.8000), (0.0, 0.0, 90.0)),
    }
    default_position, default_rpy = base_defaults[robot_number]
    if robot_number == 1:
        base_position, base_rpy = default_position, default_rpy
    else:
        base_position = tuple(
            float(settings.value(f"robot{robot_number}/world_pose/{axis}", default))
            for axis, default in zip(("x", "y", "z"), default_position)
        )
        base_rpy = tuple(
            float(settings.value(f"robot{robot_number}/world_pose/{axis}", default))
            for axis, default in zip(("roll", "pitch", "yaw"), default_rpy)
        )
    if not all(math.isfinite(value) for value in local_position + local_rpy + base_position + base_rpy):
        raise ValueError("Robot product pose contains a non-finite value.")
    world_position, world_rpy = robot_pose_to_world(
        local_position, local_rpy, base_position, base_rpy
    )
    return (
        f"ROBOT {robot_number} → WORLD: "
        f"XYZ=({world_position[0]:.6f}, {world_position[1]:.6f}, "
        f"{world_position[2]:.6f}) m  |  "
        f"RPY=({world_rpy[0]:.4f}, {world_rpy[1]:.4f}, "
        f"{world_rpy[2]:.4f})°"
    )
