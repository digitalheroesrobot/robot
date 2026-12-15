import numpy as np
import pytest

from core.world_pose import (
    build_cad_to_world_transform,
    world_rpy_to_rotation_matrix,
)


def test_world_axes_form_the_declared_right_handed_frame():
    x_axis = np.array([1.0, 0.0, 0.0])
    y_axis = np.array([0.0, 1.0, 0.0])
    z_axis = np.array([0.0, 0.0, 1.0])
    assert np.allclose(np.cross(x_axis, y_axis), z_axis, atol=1e-12)


def test_world_yaw_rotates_cad_x_about_world_z():
    rotation = world_rpy_to_rotation_matrix((0.0, 0.0, 90.0))
    assert np.allclose(rotation @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)


def test_world_roll_pitch_axes_follow_control_station_zyx_convention():
    roll = world_rpy_to_rotation_matrix((90.0, 0.0, 0.0))
    pitch = world_rpy_to_rotation_matrix((0.0, 90.0, 0.0))
    assert np.allclose(roll @ [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], atol=1e-12)
    assert np.allclose(pitch @ [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], atol=1e-12)


def test_cad_origin_remains_fixed_and_rotation_does_not_use_mesh_center():
    origin_world = np.array([0.59, 0.005, 1.2], dtype=np.float64)
    transform = build_cad_to_world_transform((0.0, 0.0, 90.0), origin_world)

    cad_origin_world = (transform @ [0.0, 0.0, 0.0, 1.0])[:3]
    cad_point_world = (transform @ [1.0, 0.0, 0.0, 1.0])[:3]

    assert np.allclose(cad_origin_world, origin_world, atol=1e-12)
    assert np.allclose(cad_point_world, origin_world + [0.0, 1.0, 0.0], atol=1e-12)


@pytest.mark.parametrize(
    "rpy,position",
    [
        ((float("nan"), 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, float("inf"), 0.0)),
    ],
)
def test_world_transform_rejects_non_finite_inputs(rpy, position):
    with pytest.raises(ValueError):
        build_cad_to_world_transform(rpy, position)
