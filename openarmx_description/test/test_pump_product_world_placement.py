import importlib.util
import math
from pathlib import Path


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "pump_product_rviz_visualizer.py"
)
SPEC = importlib.util.spec_from_file_location(
    "pump_product_rviz_visualizer", SCRIPT_PATH
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_highest_rotated_vertex_is_aligned_to_world_hook_target():
    vertices = [
        (-0.2, -0.1, 0.0),
        (0.2, -0.1, 0.0),
        (0.0, 0.1, 0.5),
        (0.0, 0.0, 0.8),
    ]
    rpy = (math.radians(15.0), math.radians(-20.0), math.radians(35.0))
    placement = MODULE.calculate_world_placement(
        vertices, (0.3, -0.2, 0.7), rpy
    )
    highest = placement["highest_local_rotated"]
    world_highest = tuple(
        placement["translation"][axis] + highest[axis]
        for axis in range(3)
    )
    assert all(
        abs(actual - expected) < 1e-9
        for actual, expected in zip(world_highest, (0.0, 0.0, 1.4))
    )


def test_millimeter_stl_is_scaled_before_world_alignment():
    vertices = [
        (0.0, 0.0, 0.0),
        (100.0, 0.0, 0.0),
        (0.0, 50.0, 200.0),
    ]
    placement = MODULE.calculate_world_placement(
        vertices, (0.0, 0.0, 1.4), (0.0, 0.0, 0.0)
    )
    assert placement["scale"] == 0.001
    assert abs(placement["center"][2] - 1.3) < 1e-9



def test_hanger_mounting_end_starts_at_product_top_and_extends_world_up():
    triangles = [
        ((-5.0, -10.0, -2.0), (5.0, -10.0, -2.0), (0.0, -10.0, 2.0)),
        ((-5.0, 90.0, -2.0), (5.0, 90.0, -2.0), (0.0, 90.0, 2.0)),
    ]
    product_yaw = math.radians(37.0)
    placement = MODULE.calculate_vertical_hanger_placement(
        triangles, (0.0, 0.0, 1.4), product_yaw
    )
    anchor_world_rotated = MODULE.rotate_rpy(
        placement["anchor_local"], *placement["rpy"]
    )
    anchor_world = tuple(
        placement["translation"][axis]
        + anchor_world_rotated[axis] * placement["scale"]
        for axis in range(3)
    )
    assert all(
        abs(actual - expected) < 1e-9
        for actual, expected in zip(anchor_world, (0.0, 0.0, 1.4))
    )

    local_up_in_world = MODULE.rotate_rpy((0.0, 1.0, 0.0), *placement["rpy"])
    assert abs(local_up_in_world[0]) < 1e-9
    assert abs(local_up_in_world[1]) < 1e-9
    assert abs(local_up_in_world[2] - 1.0) < 1e-9
    assert placement["rpy"][0] == math.pi / 2.0
    assert placement["rpy"][1] == 0.0
    assert placement["rpy"][2] == product_yaw
